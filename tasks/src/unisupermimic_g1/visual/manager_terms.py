"""UniLab command and observation terms for the SuperVisualMimic task."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast

import numpy as np
import torch
from unilab.base.reset_selection import ResetSelection, is_reset_selection
from unilab.base.reset_selectors import resolve_reset_env_ids
from unilab.managers import CommandTermCfg, EventTermCfg, SceneEntityCfg

from unisupermimic.contracts.codec import FloatingBaseState

from ..manager_terms import (
    SuperMimicAction,
    SuperMimicActionCfg,
    SuperMimicCommand,
    SuperMimicCommandCfg,
    SuperMimicContextEvent,
)
from ..mdp import MAX_STEP_REWARD, compile_step_path_function, step_path_compile_backend
from .gencoord import GenCoordCodec
from .mdp import (
    CAMERA_NOISE_DIM,
    SENSOR_HISTORY_LENGTH,
    SENSOR_POSE_DIM,
    BoxTerrainProbeAdapter,
    DepthSensor,
    UniRayDepthAdapter,
    VisualMDP,
    state_sensor_pose,
)
from .motion import VisualMotionLib
from .reset_sampling import ReturnSampler, ReturnSamplerCfg
from .terrain import NUM_PROBES, TerrainProbe

if TYPE_CHECKING:
    from unilab.base.entity import Entity
    from unilab.managers.types import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _fit_camera_capsules(
    mjcf_path: str,
    body_names: Sequence[str],
    camera_body: str,
    num_envs: int,
    device: torch.device,
):
    import mujoco

    from .body_shape import fit_body_capsules
    from .depth import BodyCapsules

    model = mujoco.MjModel.from_xml_path(mjcf_path)  # pyright: ignore[reportAttributeAccessIssue]
    bodies = [int(model.body(name).id) for name in body_names if name not in {"world", camera_body}]
    fitted = fit_body_capsules(model, bodies)
    names = tuple(model.body(body).name for body in fitted.bodies)

    def per_env(values: np.ndarray) -> torch.Tensor:
        return (
            torch.as_tensor(values, dtype=torch.float32, device=device)
            .unsqueeze(0)
            .expand(num_envs, *values.shape)
        )

    return BodyCapsules(
        names,
        per_env(fitted.start),
        per_env(fitted.end),
        per_env(fitted.radius),
    )


def _make_depth_camera(
    boxes: torch.Tensor,
    body_names: Sequence[str],
    mjcf_path: str,
    depth_noise: bool,
) -> DepthSensor:
    from .depth import DepthCamera, DepthCameraCfg, DepthNoiseCfg

    camera_cfg = DepthCameraCfg(
        sees_robot=True,
        noise=DepthNoiseCfg(enabled=depth_noise),
    )
    capsules = _fit_camera_capsules(
        mjcf_path,
        body_names,
        camera_cfg.body,
        boxes.shape[0],
        boxes.device,
    )
    return DepthCamera(boxes, body_names, camera_cfg, capsules=capsules)


def visual_action_target(
    default_q: torch.Tensor,
    encoder_bias: torch.Tensor,
    action_scale: torch.Tensor,
    action: torch.Tensor,
) -> torch.Tensor:
    """Compensate the simulated encoder bias in a physical joint target."""
    return default_q + action_scale * action - encoder_bias


@dataclass(kw_only=True)
class VisualActionCfg(SuperMimicActionCfg):
    """Visual-recipe action configuration with encoder-bias compensation."""

    def build(self, env: ManagerBasedRlEnv) -> VisualAction:
        return VisualAction(self, env)


class VisualAction(SuperMimicAction):
    """Apply ``default_q + scale * action - encoder_bias`` to the real robot."""

    def apply_actions(self) -> None:
        self._target.copy_(
            visual_action_target(
                self._command.default_q,
                self._command.xi[:, 1:30],
                self._alpha,
                self._raw_actions,
            )
        )
        cast("Entity", self._entity).set_full_width_joint_position_target(self._target)


class VisualContextEvent(SuperMimicContextEvent):
    """Sample foot friction, torso CoM, and encoder bias once per simulated world."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
        if cfg.mode != "startup":
            raise ValueError("VisualContextEvent requires startup mode")
        super().__init__(cfg, env)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        command_name: str = "motion",
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
        ground_asset_cfg: SceneEntityCfg | None = None,
        randomize_friction: bool = True,
    ) -> None:
        super().__call__(
            env,
            env_ids,
            command_name,
            asset_cfg,
            ground_asset_cfg,
            randomize_friction,
        )
        command = _command(env, self._command_name)
        if command.eval_mode:
            command.xi[:, 1:30] = 0.0
        else:
            command.xi[:, 1:30] = env.rng.uniform(-0.01, 0.01, (env.num_envs, 29))


@dataclass(kw_only=True)
class VisualCommandCfg(SuperMimicCommandCfg):
    """Motion, terrain, and delayed-depth settings of SuperVisualMimic."""

    goal_frames: int = 10
    src_fps: float = 50.0
    variants: tuple[int, ...] | None = None
    box_pool_size: int = 16
    motion_share: float = 0.5
    depth_noise: bool = True
    depth_lag: tuple[int, int] = (3, 4)

    def build(self, env: ManagerBasedRlEnv) -> VisualCommand:
        return VisualCommand(self, env)


class VisualCommand(SuperMimicCommand):
    """Reference motion plus physical box terrain and real/imagined sensor aux."""

    cfg: VisualCommandCfg  # pyright: ignore[reportIncompatibleVariableOverride]
    motion: VisualMotionLib
    mdp: VisualMDP
    supports_reset_selection: ClassVar[bool] = False

    def __init__(self, cfg: VisualCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._validate_visual_cfg(cfg)
        device = self._device
        self.motion = VisualMotionLib(cfg.motion_files, self.kin, device, src_fps=cfg.src_fps)
        self.bin_G = torch.zeros(self.motion.num_bins, dtype=torch.float32, device=device)
        self.bin_w_avg = torch.full(
            (self.motion.num_bins,), 1.0 / self.motion.num_bins, device=device
        )
        self._return_sampler = ReturnSampler(
            ReturnSamplerCfg(gamma=cfg.gamma),
            self.motion.num_bins,
            self.motion.num_frames,
            self.num_envs,
            MAX_STEP_REWARD,
            device,
        )
        if self.motion.terrain_table.shape[1] != cfg.box_pool_size:
            raise ValueError(
                f"box_pool_size={cfg.box_pool_size} does not match motion terrain "
                f"pool {self.motion.terrain_table.shape[1]}"
            )
        variants = (
            cfg.variants
            if cfg.variants is not None
            else ((8,) if cfg.eval_mode else tuple(range(8)))
        )
        available = set(self.motion.variants.detach().cpu().tolist())
        if not variants or any(variant not in available for variant in variants):
            raise ValueError(
                f"terrain variants {variants} are unavailable in pack variants {sorted(available)}"
            )
        self._variants = torch.tensor(variants, dtype=torch.int64, device=device)
        self._box_entities = [
            cast("Entity", env.scene[f"box_{slot:02d}"]) for slot in range(cfg.box_pool_size)
        ]
        for slot, entity in enumerate(self._box_entities):
            name = f"box_{slot:02d}"
            entity.bind_mocap_pose_write(name, term_name="supervisualmimic_boxes")
            entity.bind_geom_size_write(term_name="supervisualmimic_boxes")

        probe = _build_terrain_probe(cfg.mjcf_path, self.kin.body_names, device)
        terrain_adapter = BoxTerrainProbeAdapter(self.kin, self.motion, probe)

        def camera_factory(boxes: torch.Tensor, body_names: Sequence[str]) -> DepthSensor:
            return _make_depth_camera(boxes, body_names, cfg.mjcf_path, cfg.depth_noise)

        camera_adapter = UniRayDepthAdapter(self.kin, self.motion, camera_factory)
        self.mdp = VisualMDP(
            self.kin,
            self.motion,
            self.default_q[0].clone(),
            GenCoordCodec(decimation=4),
            self.mdp.cfg,
            goal_frames=cfg.goal_frames,
            history_length=cfg.history_length,
            camera=camera_adapter,
            terrain_probe=terrain_adapter,
            motion_share=cfg.motion_share,
            depth_lag=cfg.depth_lag,
        )
        self.codec = self.mdp.codec
        if cfg.compile:
            self.mdp.compile_step_path()
            self._read_state = compile_step_path_function(
                self._read_state_eager, step_path_compile_backend(torch.device(device))
            )
        self.terrain_id = torch.zeros(self.num_envs, dtype=torch.int64, device=device)
        self.sensor_pose = torch.zeros(
            (self.num_envs, SENSOR_HISTORY_LENGTH, SENSOR_POSE_DIM),
            dtype=torch.float32,
            device=device,
        )
        self.camera_noise = torch.zeros(
            (self.num_envs, CAMERA_NOISE_DIM), dtype=torch.float32, device=device
        )
        self._reset_aux_carrier = {name: value.clone() for name, value in self.aux().items()}
        self._live_aux_carrier = {name: value.clone() for name, value in self.aux().items()}

    @staticmethod
    def _validate_visual_cfg(cfg: VisualCommandCfg) -> None:
        if cfg.goal_frames != 10:
            raise ValueError(f"SuperVisualMimic requires goal_frames=10, got {cfg.goal_frames}")
        if cfg.box_pool_size != 16:
            raise ValueError(f"SuperVisualMimic requires 16 mocap boxes, got {cfg.box_pool_size}")
        if not isinstance(cfg.depth_noise, bool):
            raise TypeError("VisualCommandCfg depth_noise must be bool")
        low, high = cfg.depth_lag
        if not 0 <= low <= high < SENSOR_HISTORY_LENGTH:
            raise ValueError(f"depth_lag must be within [0, 4], got {cfg.depth_lag}")
        if isinstance(cfg.motion_share, bool) or not 0.0 <= cfg.motion_share <= 1.0:
            raise ValueError(f"motion_share must be in [0, 1], got {cfg.motion_share}")
        if cfg.variants is not None:
            if not cfg.variants or any(
                isinstance(variant, bool) or not isinstance(variant, int)
                for variant in cfg.variants
            ):
                raise ValueError("VisualCommandCfg variants must be non-empty integer IDs")

    def reset_probabilities(self, update: torch.Tensor | None = None) -> torch.Tensor:
        del update
        return self._return_sampler.probabilities()

    def sample_frames(self, bins: torch.Tensor, random: torch.Tensor) -> torch.Tensor:
        return self.motion.sample_frames(bins, random)

    def aux(self) -> dict[str, torch.Tensor]:
        """Return the live auxiliary tensors without copying."""
        return VisualMDP.visual_aux(self.f, self.terrain_id, self.sensor_pose, self.camera_noise)

    def observation(self) -> torch.Tensor:
        return self.mdp.real_observation(self.state(), self.a_prev, self.xi, self.aux())

    def goal(self, num_frames: int) -> torch.Tensor:
        if num_frames != 10:
            raise ValueError(f"SuperVisualMimic goals have 10 frames, got {num_frames}")
        return self.mdp.goal(self.state(), self.aux())

    def reset(
        self,
        env_ids: torch.Tensor | slice | ResetSelection | None = None,
        *,
        publish_metrics: bool = True,
    ) -> dict[str, float]:
        if isinstance(env_ids, slice):
            raise TypeError("VisualCommand resets take env indices, not a slice")
        if is_reset_selection(env_ids):
            raise RuntimeError(
                "SuperVisualMimic fixed-shape reset is unsupported: the public Entity API "
                "provides no mask-based mocap-pose/geom-size write; disable masked autoreset "
                "and autoreset_cuda_graph for this task"
            )
        ids = resolve_reset_env_ids(
            cast(torch.Tensor | None, env_ids),
            num_envs=self.num_envs,
            device=self._device,
            owner="VisualCommand.reset",
        )
        if ids.numel() == 0:
            return {}
        result = super().reset(ids, publish_metrics=publish_metrics)
        self._reset_visual_rows(ids)
        return result

    def clamp_reset_joints(self, position: torch.Tensor) -> torch.Tensor:
        return torch.clamp(position, self.mdp.soft_lo, self.mdp.soft_hi)

    def _reset_visual_rows(self, ids: torch.Tensor) -> None:
        clips = self.motion.clip_id[self.f[ids]]
        draw = (self._rng.random((ids.numel(),)) * self._variants.numel()).long()
        variants = self._variants[draw]
        terrain_ids = self.motion.terrain_ids(clips, variants)
        boxes = self.motion.terrain_table[terrain_ids]
        self.terrain_id[ids] = terrain_ids

        origins = self._env_origins[ids]
        half_sizes = 0.5 * boxes[..., 7:10]
        poses = boxes[..., :7].clone()
        poses[..., :3] += origins.unsqueeze(1)
        poses_host = poses.detach().cpu().numpy()
        for slot, entity in enumerate(self._box_entities):
            entity.write_geom_size_to_sim(
                half_sizes[:, slot].unsqueeze(1),
                env_ids=ids,
                term_name="supervisualmimic_boxes",
            )
            entity.write_mocap_pose_to_sim(
                poses_host[:, slot],
                env_ids=ids,
                term_name="supervisualmimic_boxes",
            )

        pose = state_sensor_pose(cast(FloatingBaseState, self._reset_state_carrier))
        pose = pose[ids]
        history = pose.unsqueeze(1).expand(-1, SENSOR_HISTORY_LENGTH, -1)
        noise = self._rng.uniform(-1.0, 1.0, (ids.numel(), CAMERA_NOISE_DIM))
        self.sensor_pose[ids] = history
        self.camera_noise[ids] = noise
        reset_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self._device)
        reset_mask[ids] = True
        for name, carrier in self._reset_aux_carrier.items():
            live = self.aux()[name]
            mask = reset_mask.reshape((self.num_envs,) + (1,) * (live.ndim - 1))
            carrier.copy_(torch.where(mask, live, carrier))

    def _update_command(self) -> None:
        clips = self.motion.clip_id[self.f]
        if not self.eval_mode:
            clip_end = self.f + 1 >= self.motion.clip_end[clips]
            timed_out = self._env.termination_manager.time_outs & ~clip_end  # pyright: ignore[reportAttributeAccessIssue]
            self._return_sampler.update(
                self.f,
                self._env.reward_buf,  # pyright: ignore[reportAttributeAccessIssue]
                self._env.termination_manager.terminated,
                clip_end,
                timed_out,
            )
        super()._update_command()
        self.f.copy_(torch.minimum(self.f, self.motion.clip_end[clips]))
        history = torch.cat(
            (self.sensor_pose[:, 1:], state_sensor_pose(self.state()).unsqueeze(1)), dim=1
        )
        self.sensor_pose.copy_(history)

    def refresh_live_state(self) -> None:
        super().refresh_live_state()
        for name, carrier in self._live_aux_carrier.items():
            carrier.copy_(self.aux()[name])

    @property
    def reset_aux_carrier(self) -> dict[str, torch.Tensor]:
        """Fixed-address auxiliary values written by the latest reset of each row."""
        return self._reset_aux_carrier

    @property
    def live_aux_carrier(self) -> dict[str, torch.Tensor]:
        """Fixed-address post-step, pre-reset auxiliary mirror."""
        return self._live_aux_carrier

    def close(self) -> None:
        """Release cached UniRay cameras."""
        self.mdp.close()


def _build_terrain_probe(
    mjcf_path: str, body_names: list[str], device: torch.device
) -> TerrainProbe:
    """Extract the 48 sphere/capsule endpoint probes from the visual G1 MJCF."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(mjcf_path)  # pyright: ignore[reportAttributeAccessIssue]
    rows: list[int] = []
    local: list[np.ndarray] = []
    radii: list[float] = []
    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])
        body_name = model.body(body_id).name
        if body_name not in body_names or model.geom_contype[geom_id] == 0:
            continue
        kind = model.geom_type[geom_id]
        center = model.geom_pos[geom_id]
        size = model.geom_size[geom_id]
        centers: tuple[np.ndarray, ...]
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:  # pyright: ignore[reportAttributeAccessIssue]
            centers = (center,)
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:  # pyright: ignore[reportAttributeAccessIssue]
            flat_rotation = np.zeros(9)
            mujoco.mju_quat2Mat(flat_rotation, model.geom_quat[geom_id])  # pyright: ignore[reportAttributeAccessIssue]
            axis = flat_rotation.reshape(3, 3)[:, 2] * size[1]
            centers = (center + axis, center - axis)
        else:
            name = model.geom(geom_id).name
            raise ValueError(f"SuperVisualMimic probe requires sphere/capsule geoms, got {name}")
        row = body_names.index(body_name)
        for point in centers:
            near = [
                index
                for index, other_row in enumerate(rows)
                if other_row == row and np.linalg.norm(local[index] - point) < 0.03
            ]
            if near:
                radii[near[0]] = max(radii[near[0]], float(size[0]))
            else:
                rows.append(row)
                local.append(point.copy())
                radii.append(float(size[0]))
    if len(rows) != NUM_PROBES:
        raise ValueError(
            f"SuperVisualMimic MJCF produced {len(rows)} probe points; expected {NUM_PROBES}"
        )
    return TerrainProbe(
        torch.tensor(rows, dtype=torch.int64, device=device),
        torch.tensor(np.stack(local), dtype=torch.float32, device=device),
        torch.tensor(radii, dtype=torch.float32, device=device),
    )


def _command(env: ManagerBasedRlEnv, command_name: str) -> VisualCommand:
    try:
        command = env.command_manager.get_term(command_name)
    except KeyError as exc:
        raise KeyError(f"Visual command term '{command_name}' not found") from exc
    if not isinstance(command, VisualCommand):
        raise TypeError(
            f"Command term '{command_name}' is {type(command).__name__}, expected VisualCommand"
        )
    return command


def visual_obs(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    return _command(env, command_name).observation()


def visual_goal(
    env: ManagerBasedRlEnv, command_name: str = "motion", num_frames: int = 10
) -> torch.Tensor:
    return _command(env, command_name).goal(num_frames)


def visual_reward(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    command = _command(env, command_name)
    aux = command.aux()
    aux["f"] = aux["f"] + 1
    return command.mdp.reward(command.state(), aux, env.action_manager.action, command.a_prev)


def visual_termination(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    command = _command(env, command_name)
    aux = command.aux()
    aux["f"] = aux["f"] + 1
    return command.mdp.termination(command.state(), aux)


__all__ = [
    "VisualAction",
    "VisualActionCfg",
    "VisualCommand",
    "VisualCommandCfg",
    "VisualContextEvent",
    "visual_action_target",
    "visual_goal",
    "visual_obs",
    "visual_reward",
    "visual_termination",
]
