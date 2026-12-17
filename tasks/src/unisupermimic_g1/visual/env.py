"""SuperVisualMimic environment publication and mjwarp factory."""

from __future__ import annotations

from typing import Any

import torch
from unilab.base.backend_factory import create_backend, env_backend_kwargs
from unilab.base.cpu_runtime import apply_cpu_confinement
from unilab.base.entity import EntityCfg
from unilab.base.torch_env import TorchEnvState
from unilab.envs.manager_based_rl_env import ManagerBasedRlEnvCfg
from unisim.backend.base import SimBackend

from unisupermimic.contracts import TRANSITION_KEY

from ..env import SuperMimicManagerBasedRlEnv
from .manager_terms import VisualCommand


class VisualManagerBasedRlEnv(SuperMimicManagerBasedRlEnv):
    """Publish pre-action visual aux and post-reset visual current records."""

    def __init__(self, cfg: ManagerBasedRlEnvCfg, backend: SimBackend, num_envs: int):
        super().__init__(cfg, backend, num_envs)
        if not isinstance(self._supermimic_command, VisualCommand):
            raise TypeError("SuperVisualMimic requires exactly one VisualCommand term")
        self._visual_command = self._supermimic_command
        self._visual_pre_aux: dict[str, torch.Tensor] | None = None

    def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
        self._visual_pre_aux = {
            name: value.detach().clone() for name, value in self._visual_command.aux().items()
        }
        return super().apply_action(actions, state)

    def _update_state_in_read_phase(self, state: TorchEnvState) -> TorchEnvState:
        updated = super()._update_state_in_read_phase(state)
        if self._visual_pre_aux is None:
            raise RuntimeError("SuperVisualMimic update_state requires a pre-action aux snapshot")
        # The base transition already carries pre-action f. Add the remaining
        # fields from the same snapshot, never from post-reset command storage.
        updated.info[TRANSITION_KEY].update(self._visual_pre_aux)
        self._visual_pre_aux = None
        return updated

    def _current_info_into(
        self,
        target: dict[str, torch.Tensor] | None,
        reset_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        current = super()._current_info_into(target, reset_mask)
        command = self._visual_command
        if reset_mask is None:
            aux = command.aux()
        else:
            aux = {}
            for name, written in command.reset_aux_carrier.items():
                live = command.live_aux_carrier[name]
                mask = reset_mask.reshape((reset_mask.shape[0],) + (1,) * (written.ndim - 1))
                aux[name] = torch.where(mask, written, live)
        if target is None:
            current.update({name: value.detach().clone() for name, value in aux.items()})
        else:
            for name, value in aux.items():
                target[name].copy_(value)
        return current

    def close(self) -> None:
        try:
            self._visual_command.close()
        finally:
            super().close()


def make_visual_env(
    cfg: ManagerBasedRlEnvCfg,
    num_envs: int = 1,
    backend_type: str = "mjwarp",
) -> VisualManagerBasedRlEnv:
    """Construct the visual task through UniLab's public backend factory."""
    if backend_type != "mjwarp":
        raise ValueError(f"SuperVisualMimic supports only 'mjwarp', got {backend_type!r}")
    if not isinstance(cfg, ManagerBasedRlEnvCfg):
        raise TypeError("make_visual_env expected ManagerBasedRlEnvCfg")
    if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
        raise ValueError(f"num_envs must be a positive integer, got {num_envs!r}")
    assert cfg.scene is not None
    robot_cfg = cfg.scene.entities["robot"]
    if not isinstance(robot_cfg, EntityCfg):
        raise TypeError("SuperVisualMimic robot scene entity must be an EntityCfg")
    if robot_cfg.root_body_name is None:
        raise ValueError("SuperVisualMimic requires robot.root_body_name")
    if robot_cfg.geom_names is None:
        raise ValueError("SuperVisualMimic requires the sphere/capsule G1 geom_names")
    for slot in range(16):
        name = f"box_{slot:02d}"
        if name not in cfg.scene.entities:
            raise ValueError(f"SuperVisualMimic scene is missing mocap entity {name}")
    cfg.validate()
    if cfg.fixed_model_variants is not None:
        raise ValueError("SuperVisualMimic does not support fixed model variants")
    apply_cpu_confinement(cfg.cpu_ids)
    backend = create_backend(
        backend_type,
        cfg.scene,
        num_envs,
        cfg.sim_dt,
        body_state_required=True,
        base_name=robot_cfg.root_body_name,
        **env_backend_kwargs(cfg),
    )
    try:
        return VisualManagerBasedRlEnv(cfg, backend, num_envs)
    except Exception:
        backend.cleanup_scene_assets()
        raise


__all__ = ["VisualManagerBasedRlEnv", "make_visual_env"]
