"""UniLab/MJWarp environment adapter for the visual parkour task.

This adapter deliberately subclasses the existing G1 manager environment and
command lifecycle. The visual-specific additions are terrain identity, camera
noise/sensor state, box placement, and visual MDP records; the existing G1
reset transaction and backend factory remain the single physics path.
"""

from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import torch
from unilab.base.entity import EntityCfg
from unilab.base.reset_selection import ResetSelection
from unilab.base.reset_selectors import resolve_reset_env_ids
from unilab.envs.manager_based_rl_env import ManagerBasedRlEnvCfg, make_manager_based_rl_env
from unilab.envs.mdp import RayScan
from unisim.backend.base import SimBackend
from unisim.backend.mujoco.backend import MuJoCoBackend

from unisupermimic.contracts import STATE_KEY, TRANSITION_KEY
from unisupermimic.contracts.geometry import mat_to_quat, quat_to_mat
from unisupermimic_g1.env import SUPPORTED_BACKENDS, SuperMimicManagerBasedRlEnv
from unisupermimic_g1.manager_terms import SuperMimicCommand, SuperMimicCommandCfg
from unisupermimic_g1.reset_sampling import ReturnSamplerCfg
from unisupermimic_g1.robot import COLLISION_GEOM_NAMES

from .adapters.g1 import G1BodyPose
from .codec import GenCoordCodec
from .data.terrain_motion import BOX_POOL_SIZE, TerrainMotionCommand, TerrainMotionDataset
from .mdp.visual import CAMERA_NOISE_DIM, SENSOR_LAG, VisualParkourMdp
from .perception.depth_noise import DepthNoiseConfig
from .perception.ray_camera import (
    RayCameraDepth,
    RayCameraDepthConfig,
    apply_mount_noise,
    max_ray_distance,
)
from .perception.sensing import SensorHistory
from .terrain.probe import TerrainProbe
from .terrain.unilab import UniLabTerrainBoxWriter, box_entity_configs, box_name, mocap_entity_xml


def _sample_terrain_variants(allowed: torch.Tensor, count: int) -> torch.Tensor:
    """Sample only from the active train or evaluation variant table."""
    if allowed.ndim != 1 or allowed.numel() == 0:
        raise ValueError("allowed terrain variants must be a non-empty vector")
    indices = torch.randint(0, allowed.numel(), (count,), device=allowed.device)
    return allowed[indices]


def _validate_motion_terrain_source(motion: Any, dataset: TerrainMotionDataset) -> None:
    """Fail closed unless reset motion and terrain reference share the same source rows."""
    source = dataset.root_state
    device = motion.root_p.device
    for storage_dtype in (torch.float16, torch.float32):
        expected = source.to(device=device, dtype=storage_dtype).float()
        expected_rotation = quat_to_mat(expected[:, 3:7])
        fields_match = (
            torch.equal(motion.root_p, expected[:, :3])
            and torch.equal(motion.root_R, expected_rotation)
            and torch.equal(motion.q, expected[:, 7:36])
            and torch.equal(motion.root_v, expected[:, 36:39])
            and torch.equal(motion.root_w, expected[:, 39:42])
            and torch.equal(motion.qd, expected[:, 42:71])
        )
        if fields_match:
            return

    expected = source.to(device=device, dtype=torch.float32)
    actual = (
        motion.root_p,
        motion.root_R,
        motion.q,
        motion.root_v,
        motion.root_w,
        motion.qd,
    )
    reference = (
        expected[:, :3],
        quat_to_mat(expected[:, 3:7]),
        expected[:, 7:36],
        expected[:, 36:39],
        expected[:, 39:42],
        expected[:, 42:71],
    )
    names = (
        "root_pos",
        "root_rotation",
        "joint_pos",
        "root_lin_vel",
        "root_ang_vel",
        "joint_vel",
    )
    errors = ", ".join(
        f"{name}={float((value - target).abs().max().item()):.6g}"
        for name, value, target in zip(names, actual, reference, strict=True)
    )
    raise ValueError(
        "terrain clips and compact motion library do not contain the same reference states "
        f"(max absolute errors: {errors})"
    )


@dataclass(kw_only=True)
class VisualParkourCommandCfg(SuperMimicCommandCfg):
    """G1 command configuration with official clip terrain and visual sensors."""

    terrain_dir: str = ""
    return_sampler: ReturnSamplerCfg | None = field(default_factory=ReturnSamplerCfg)
    reset_joint_limit_factor: float = 0.9
    terrain_train_variants: tuple[int, ...] = tuple(range(8))
    terrain_test_variants: tuple[int, ...] = (8, 9)
    camera_body: str = "torso_link"
    camera_noise: bool = True
    write_geom_sizes: bool = True
    deferred_geom_sizes: bool = False
    use_mocap: bool = True

    def build(self, env: Any) -> "VisualParkourCommand":
        return VisualParkourCommand(self, env)


class VisualParkourCommand(SuperMimicCommand):
    """Existing G1 command lifecycle extended with terrain and visual aux state."""

    supports_reset_selection = True
    cfg: VisualParkourCommandCfg

    def __init__(self, cfg: VisualParkourCommandCfg, env: Any):
        super().__init__(cfg, env)
        allowed_variants = (
            cfg.terrain_test_variants if cfg.eval_mode else cfg.terrain_train_variants
        )
        self._terrain_train_variants = torch.tensor(
            allowed_variants, dtype=torch.int64, device=self._device
        )
        tracking_mdp = self.mdp
        self.terrain_dataset = TerrainMotionDataset.from_clip_directory(
            cfg.terrain_dir,
            train_variants=cfg.terrain_train_variants,
            test_variants=cfg.terrain_test_variants,
        )
        if self.terrain_dataset.frame_count != self.motion.num_frames:
            raise ValueError(
                "terrain clips and motion library disagree: "
                f"{self.terrain_dataset.frame_count} != {self.motion.num_frames} frames"
            )
        if self.terrain_dataset.names and tuple(self.motion.names) != self.terrain_dataset.names:
            raise ValueError("terrain clips and compact motion library have different clip order")
        terrain_lengths = self.terrain_dataset.clip_lengths.to(self.motion.clip_len.device)
        if not torch.equal(self.motion.clip_len, terrain_lengths):
            raise ValueError("terrain clips and compact motion library have different clip lengths")
        _validate_motion_terrain_source(self.motion, self.terrain_dataset)
        self.terrain_command = TerrainMotionCommand(
            self.terrain_dataset, self.num_envs, device=self._device
        )
        self.camera_noise = torch.zeros(
            self.num_envs, CAMERA_NOISE_DIM, dtype=torch.float32, device=self._device
        )
        self.sensor_aux = torch.zeros(self.num_envs, 7, dtype=torch.float32, device=self._device)
        self.sensor_joint = torch.zeros(
            self.num_envs, self.motion.q.shape[-1], dtype=torch.float32, device=self._device
        )
        self.sensor_history = SensorHistory(lag=SENSOR_LAG, noise_dim=CAMERA_NOISE_DIM)
        self.sensor_history.begin(self.sensor_aux, self.sensor_joint)
        if _RAY_PATTERN is None:
            raise RuntimeError(
                "RayCamera pattern is not configured; construct this environment through "
                "build_visual_env_from_hydra"
            )
        body_pose = G1BodyPose(cfg.mjcf_path, self._device)
        terrain_table = self.terrain_dataset.terrain_boxes.flatten(0, 1)
        ray_pattern = _RAY_PATTERN.pattern
        self.depth_camera = RayCameraDepth(
            ray_pattern.directions(self._device),
            torch.tensor(ray_pattern.forward, dtype=torch.float32, device=self._device),
            RayCameraDepthConfig(noise=DepthNoiseConfig(enabled=cfg.camera_noise)),
        ).to(self._device)
        self.ray_renderer = RayCameraExternalRenderer(self, body_pose)
        self.terrain_probe = _build_probe_from_command(self, body_pose, terrain_table).to(
            self._device
        )
        self.mdp = cast(
            Any,
            VisualParkourMdp(
                GenCoordCodec(self.motion.q.shape[-1], self.default_q[0], dt=CONTROL_DT),
                self.terrain_command.dataset.directions,
                self.depth_camera,
                terrain_probe=self.terrain_probe,
                ray_renderer=self.ray_renderer,
                default_joint_pos=self.default_q[0],
                tracking_mdp=tracking_mdp,
            ),
        )
        self.ray_distance: torch.Tensor | None = None
        self._terrain_writer = UniLabTerrainBoxWriter(
            [env.scene[box_name(slot)] for slot in range(BOX_POOL_SIZE)],
            write_sizes=cfg.write_geom_sizes,
            use_mocap=cfg.use_mocap,
            # Stage mocap writes in the same public PackedResetTransaction as
            # robot state and geom_size so reset_data cannot overwrite them.
            tensor_backend=None,
        )

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return ("robot/pelvis",) if self.robot.body_names[0].startswith("robot/") else ("pelvis",)

    def _read_state_eager(self):
        read_plan = getattr(self._env.scene, "read_plan", None)
        if read_plan is None or not read_plan.ready:
            return self.motion.ref_state(self.f)
        return super()._read_state_eager()

    def _visual_aux(self) -> dict[str, torch.Tensor]:
        aux = {
            "f": self.f,
            "terrain_id": self.terrain_command.terrain_ids,
            "camera_noise": self.camera_noise,
            "sensor_aux": self.sensor_aux,
            "sensor_joint": self.sensor_joint,
            "sensor_aux_history": self.sensor_history.aux_history,
            "sensor_joint_history": self.sensor_history.joint_history,
        }
        return aux

    def observation(self) -> torch.Tensor:
        return self.mdp.observe(self.state(), self.a_prev, None, self._visual_aux())

    def goal(self, num_frames: int) -> torch.Tensor:
        if num_frames != 1:
            raise ValueError("visual parkour goal is a single sensed depth+direction goal")
        aux = self._visual_aux()
        if self.ray_distance is not None:
            aux["ray_distance"] = self.ray_distance
        elif self.ray_renderer is not None and (
            self.ray_renderer.term is None or not self.ray_renderer.term._bound
        ):
            # ObservationManager shape preparation can ask for the goal before
            # the RayScan read phase is bound. Publish a shape-correct bootstrap
            # goal once; real collection immediately replaces it after binding.
            state = self.state()
            mdp = cast(VisualParkourMdp, self.mdp)
            reference = mdp._reference_goal(state, self.f)
            empty = reference.new_zeros(reference.shape[0], mdp.goal_dim - reference.shape[-1])
            return torch.cat((reference, empty), dim=-1)
        return self.mdp.goal(self.state(), aux)

    @torch.no_grad()
    def set_evaluation_frames(self, frames: torch.Tensor) -> None:
        """Move eval rows' scoring reference without resetting physics or terrain."""
        if not self.eval_mode:
            raise RuntimeError("reference progress can only be overridden in eval_mode")
        if frames.shape != (self.num_envs,) or frames.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"evaluation frames must be an integer tensor of shape ({self.num_envs},)"
            )
        frames = frames.to(device=self._device, dtype=torch.int64)
        if bool((frames < 0).any()) or bool((frames >= self.motion.num_frames).any()):
            raise ValueError("evaluation frames are outside the motion library")
        self.f.copy_(frames)
        self.terrain_command.frames.copy_(frames)
        self.terrain_command.clip_ids.copy_(self.terrain_command.dataset.clip_ids(frames))

    def reset(
        self, env_ids: torch.Tensor | ResetSelection | None = None, *, publish_metrics: bool = True
    ) -> dict[str, float]:
        ids = resolve_reset_env_ids(
            env_ids, num_envs=self.num_envs, device=self._device, owner="VisualParkourCommand.reset"
        )
        mask = (
            ids.mask
            if isinstance(ids, ResetSelection)
            else torch.zeros(self.num_envs, dtype=torch.bool, device=self._device)
        )
        fixed_shape = isinstance(ids, ResetSelection)
        if fixed_shape:
            rows = torch.arange(self.num_envs, device=self._device)
        else:
            rows = ids
            mask[ids] = True
        if not self._terrain_writer._bound:
            self._terrain_writer.bind()
        result = super().reset(env_ids, publish_metrics=publish_metrics)
        self.ray_distance = None
        if rows.numel():
            if self.eval_mode:
                # Official evaluation is fixed to held-out variant 8. Avoid
                # random 8/9 retries so the rollout and RNG contract are exact.
                variants = self._terrain_train_variants[0].expand(self.num_envs).clone()
            else:
                variants = _sample_terrain_variants(self._terrain_train_variants, self.num_envs)
            if fixed_shape:
                self.terrain_command.reset_masked(self.f, variants, mask)
            else:
                self.terrain_command.reset(rows, self.f[rows], variants[: rows.numel()])
            self._terrain_writer.place(
                self.terrain_command.boxes[rows], rows, self._env_origins[rows]
            )
            reset_state = self.reset_state_carrier
            reset_aux = torch.cat((reset_state[0], _rotation_to_quat(reset_state[1])), -1)
            self.sensor_history.reset(reset_aux, reset_state[4], mask)
            sensor_aux, sensor_joint, episode_noise = self.sensor_history.read()
            if not self.cfg.camera_noise:
                episode_noise = torch.zeros_like(episode_noise)
            torch.where(mask[:, None], episode_noise, self.camera_noise, out=self.camera_noise)
            torch.where(mask[:, None], sensor_aux, self.sensor_aux, out=self.sensor_aux)
            self.sensor_joint.copy_(torch.where(mask[:, None], sensor_joint, self.sensor_joint))
        return result

    def post_compute(self) -> None:
        """Advance lagged proprioception after one committed physics read."""
        super().post_compute()
        self.ray_distance = None
        state = self.state()
        current_aux = torch.cat((state[0], _rotation_to_quat(state[1])), -1)
        self.sensor_history.advance(current_aux, state[4])
        sensor_aux, sensor_joint, episode_noise = self.sensor_history.read()
        self.sensor_aux.copy_(sensor_aux)
        self.sensor_joint.copy_(sensor_joint)
        if self.cfg.camera_noise:
            self.camera_noise.copy_(episode_noise)
        else:
            self.camera_noise.zero_()


class VisualParkourManagerBasedRlEnv(SuperMimicManagerBasedRlEnv):
    """Existing selected-reset environment with visual aux record publication."""

    _visual_pre: dict[str, torch.Tensor] | None = None
    _learner_owns_goal_collection = False

    def __init__(self, cfg: ManagerBasedRlEnvCfg, backend: SimBackend, num_envs: int):
        super().__init__(cfg, backend, num_envs)
        if self._reset_state.scene_layout is not None:
            reset_state = self._reset_state

            @contextmanager
            def scoped_entity_reset(reset_mask: torch.Tensor, *, measure: Any | None = None):
                rows = torch.nonzero(reset_mask, as_tuple=False).flatten()
                reset_state.begin(rows)
                try:
                    yield reset_state
                except BaseException:
                    reset_state.abort()
                    raise
                else:
                    timer = nullcontext() if measure is None else measure("dr_reset_set_state_ms")
                    with timer:
                        reset_state.commit()

            reset_state.scoped_device_event_tensor = scoped_entity_reset
        writer = self.visual_command._terrain_writer
        writer.bind()
        if not writer.write_sizes:
            writer.bind_sizes()

    def _reset(
        self, env_ids: torch.Tensor | ResetSelection | None = None, *, seed: int | None = None
    ):
        result = super()._reset(env_ids, seed=seed)
        writer = self.visual_command._terrain_writer
        if not writer.write_sizes and self.visual_command.cfg.deferred_geom_sizes:
            if isinstance(env_ids, ResetSelection):
                rows = torch.nonzero(env_ids.mask, as_tuple=False).flatten()
            elif env_ids is None:
                rows = self._all_env_rows
            else:
                rows = resolve_reset_env_ids(
                    env_ids,
                    num_envs=self.num_envs,
                    device=self.device,
                    owner="VisualParkourManagerBasedRlEnv._reset",
                )
            if rows.numel():
                self._reset_state.begin(rows)
                try:
                    writer.place_sizes(self.visual_command.terrain_command.boxes[rows], rows)
                except BaseException:
                    self._reset_state.abort()
                    raise
                else:
                    self._reset_state.commit()
        return result

    @property
    def visual_command(self) -> VisualParkourCommand:
        return cast(VisualParkourCommand, self._supermimic_command)

    def compile_supermimic_manager_heads(self) -> None:
        """Enable the visual task's compiled reward and termination heads for learner runs."""
        compile_heads = getattr(self.visual_command.mdp, "compile_manager_heads", None)
        if callable(compile_heads):
            compile_heads()

    def configure_supermimic_learner_collection(self) -> None:
        """Configure manager heads and visual collection for learner-owned goals."""
        self.compile_supermimic_manager_heads()
        self._learner_owns_goal_collection = True

    def apply_action(self, actions: torch.Tensor, state: Any) -> torch.Tensor:
        command = self.visual_command
        self._visual_pre = {
            "terrain_id": command.terrain_command.terrain_ids.detach().clone(),
            "camera_noise": command.camera_noise.detach().clone(),
            "sensor_aux": command.sensor_aux.detach().clone(),
            "sensor_joint": command.sensor_joint.detach().clone(),
            "sensor_aux_history": command.sensor_history.aux_history.detach().clone(),
            "sensor_joint_history": command.sensor_history.joint_history.detach().clone(),
        }
        return super().apply_action(actions, state)

    def _current_info_into(
        self, target: dict[str, torch.Tensor] | None, reset_mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        info = super()._current_info_into(target, reset_mask)
        command = self.visual_command
        fresh = command._visual_aux()
        if target is None:
            info.update(
                {name: value.detach().clone() for name, value in fresh.items() if name != "f"}
            )
            return info
        for name, value in fresh.items():
            if name == "f":
                continue
            mask = (
                reset_mask.reshape((reset_mask.shape[0],) + (1,) * (value.ndim - 1))
                if reset_mask is not None
                else None
            )
            if mask is None:
                target[name].copy_(value)
            else:
                target[name].copy_(torch.where(mask, value, target[name]))
        return target

    def _update_state_in_read_phase(self, state: Any) -> Any:
        updated = super()._update_state_in_read_phase(state)
        if self._visual_pre is not None:
            transition = updated.info[TRANSITION_KEY]
            transition.update(self._visual_pre)
            self._visual_pre = None
        return updated


def make_visual_env(
    cfg: ManagerBasedRlEnvCfg, num_envs: int = 1, backend_type: str = "mjwarp"
) -> VisualParkourManagerBasedRlEnv:
    """Construct the visual environment through the common public backend factory."""
    if backend_type not in SUPPORTED_BACKENDS:
        raise ValueError(f"unsupported backend {backend_type!r}")
    assert cfg.scene is not None
    robot_cfg = cfg.scene.entities["robot"]
    if not isinstance(robot_cfg, EntityCfg):
        raise TypeError("visual parkour robot must use EntityCfg")
    if robot_cfg.root_body_name is None:
        raise ValueError("visual parkour requires robot.root_body_name")
    cfg.scene.entities.update(
        box_entity_configs(BOX_POOL_SIZE, composed=bool(cfg.scene.entity_assets))
    )
    if robot_cfg.geom_names is None:
        geom_names = (
            tuple(f"robot/{name}" for name in COLLISION_GEOM_NAMES)
            if cfg.scene.entity_assets
            else COLLISION_GEOM_NAMES
        )
        cfg.scene.entities["robot"] = replace(robot_cfg, geom_names=geom_names)
    cfg.validate()
    return cast(
        VisualParkourManagerBasedRlEnv,
        make_manager_based_rl_env(
            cfg,
            num_envs,
            backend_type=backend_type,
            env_cls=VisualParkourManagerBasedRlEnv,
        ),
    )


def register_visual_env_task(backend: str = "mjwarp") -> None:
    """Register the visual task config and selected backend once per process."""
    from unilab.base import registry
    from unilab.training import ensure_registries

    ensure_registries()
    task_name = "VisualParkourG1"
    registered = registry.list_registered_envs()
    if task_name not in registered:
        registry.register_env_config(task_name, ManagerBasedRlEnvCfg)
        registered = registry.list_registered_envs()
    if backend not in registered[task_name]["available_backends"]:
        registry.register_env(task_name, make_visual_env, sim_backend=backend)


def _configure_single_model_scene(cfg: Any, scene_xml: Path, mjcf_path: Path) -> None:
    """Configure the preferred fixed-topology model-file scene with mocap boxes."""
    from omegaconf import OmegaConf

    OmegaConf.update(cfg, "env.scene.model_file", str(scene_xml), merge=False)
    OmegaConf.update(cfg, "env.scene.entity_assets", [], merge=False)
    OmegaConf.update(cfg, "env.scene.primary_entity", None, merge=False)
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    collision_geom_names = tuple(
        model.geom(index).name
        for index in range(model.ngeom)
        if model.geom_contype[index] != 0 and model.geom(index).name
    )
    OmegaConf.update(cfg, "env.scene.entities.robot.geom_names", collision_geom_names, merge=False)
    for name, entity in box_entity_configs(BOX_POOL_SIZE, composed=False).items():
        OmegaConf.update(
            cfg,
            f"env.scene.entities.{name}",
            {
                "root_body_name": entity.root_body_name,
                "body_names": entity.body_names,
                "geom_names": entity.geom_names,
            },
            merge=False,
        )


def _configure_composed_scene(cfg: Any, scene_xml: Path, mjcf_path: Path) -> None:
    """Turn the G1/box pool into UniSim physical entity sources."""
    from omegaconf import OmegaConf

    entity_dir = scene_xml.parent / "visual_entities"
    entity_dir.mkdir(parents=True, exist_ok=True)
    floor_path = entity_dir / "floor.xml"
    floor_path.write_text(
        '<mujoco model="parkour_floor"><worldbody><body name="floor">'
        '<geom name="floor" type="plane" size="100 100 0.1" friction="0.3 0.005 0.0001"/>'
        "</body></worldbody></mujoco>",
        encoding="utf-8",
    )
    assets: list[dict[str, Any]] = [
        {
            "name": "robot",
            "source": {"model_file": str(mjcf_path)},
            "root_mode": "floating",
            "initial_state": {"position": (0.0, 0.0, 0.76), "quaternion": (1.0, 0.0, 0.0, 0.0)},
        },
        {
            "name": "floor",
            "source": {"model_file": str(floor_path)},
            "kind": "rigid",
            "root_mode": "fixed",
        },
    ]
    for slot in range(BOX_POOL_SIZE):
        name = box_name(slot)
        source = entity_dir / f"{name}.xml"
        source.write_text(mocap_entity_xml(), encoding="utf-8")
        assets.append(
            {
                "name": name,
                "source": {"model_file": str(source)},
                "kind": "rigid",
                "root_mode": "kinematic",
                "initial_state": {
                    "position": (0.0, 0.0, -1000.0),
                    "quaternion": (1.0, 0.0, 0.0, 0.0),
                },
            }
        )
    import mujoco

    robot = cfg.env.scene.entities.robot
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    robot_prefix = [str(name) for name in robot.joint_names]
    body_prefix = [str(name) for name in robot.body_names]
    actuator_prefix = [str(name) for name in robot.actuator_names]
    for key, value in {
        "physical_entity": "robot",
        "root_body_name": "robot/pelvis",
        "joint_names": tuple(f"robot/{name}" for name in robot_prefix),
        "actuator_names": tuple(f"robot/{name}" for name in actuator_prefix),
        "body_names": tuple(f"robot/{name}" for name in body_prefix),
    }.items():
        OmegaConf.update(cfg, f"env.scene.entities.robot.{key}", value, merge=False)
    OmegaConf.update(cfg, "env.scene.entities.ground.physical_entity", "floor", merge=False)
    OmegaConf.update(cfg, "env.scene.entities.ground.geom_names", ("floor/floor",), merge=False)
    for name, entity in box_entity_configs(BOX_POOL_SIZE, composed=True).items():
        OmegaConf.update(
            cfg,
            f"env.scene.entities.{name}",
            {
                "physical_entity": name,
                "root_body_name": entity.root_body_name,
                "body_names": entity.body_names,
                "geom_names": entity.geom_names,
            },
            merge=False,
        )
    OmegaConf.update(cfg, "env.scene.model_file", "", merge=False)
    OmegaConf.update(cfg, "env.scene.default_keyframe_name", None, merge=False)
    OmegaConf.update(cfg, "env.scene.primary_entity", "robot", merge=False)
    OmegaConf.update(cfg, "env.events.startup_context", None, merge=False)
    OmegaConf.update(cfg, "env.events.reset_context", None, merge=False)
    OmegaConf.update(cfg, "env.events.joint_offsets", None, merge=False)
    OmegaConf.update(cfg, "env.scene.entity_assets", assets, merge=False)


_RAY_PATTERN: Any | None = None
_RAY_TERMS: dict[int, Any] = {}


class _RayCameraRayScan(RayScan):
    """RayScan caster whose external renderer supplies the full scene pose."""

    reads_full_scene_pose = False

    def __init__(self, cfg: Any, env: Any, command: Any | None):
        super().__init__(cfg, env)
        self._visual_command = command

    def _resolve_pose_sources(self, collision: Any) -> dict[str, Any]:
        """Use the caster layout without binding live per-step scene poses."""
        del collision
        return {}

    def _validate_pose_coverage(self, collision: Any) -> None:
        """The external renderer provides every dynamic pose before tracing."""
        del collision

    def _refresh_full_pose(self, read_plan: Any) -> Any:
        """Render the camera from the independently sampled delayed sensor pose."""
        pose = super()._refresh_full_pose(read_plan)
        command = self._visual_command
        if command is None:
            raise RuntimeError("RayCamera command is not bound during a physics trace")
        if command.sensor_history.lag == (0, 0):
            return pose
        body_pose = command.ray_renderer.body_pose
        aux_state = command.sensor_aux
        robot_pos, robot_quat = body_pose(aux_state, command.sensor_joint)
        robot_pos = robot_pos + command._env_origins.unsqueeze(1)
        pos_w = pose.pos_w.clone()
        quat_w = pose.quat_w.clone()
        scene_index = {name: index for index, name in enumerate(self._pose_body_names)}
        for body_index, body_name in enumerate(body_pose.body_names):
            candidates = (body_name, f"robot/{body_name}")
            target = next((scene_index[name] for name in candidates if name in scene_index), None)
            if target is None:
                raise KeyError(f"RayScan scene has no delayed robot body {body_name!r}")
            pos_w[:, target] = robot_pos[..., body_index, :]
            quat_w[:, target] = robot_quat[..., body_index, :]
        from unisim.perception.descriptors import PoseTensorView

        return PoseTensorView(self._pose_body_names, pos_w, quat_w)

    def _refresh_attachment_rays(self, pose: Any) -> None:
        command = self._visual_command
        if command is None:
            raise RuntimeError("RayCamera command is not bound during a physics trace")
        if not command.cfg.camera_noise:
            super()._refresh_attachment_rays(pose)
            return
        if self.ray_pattern.alignment != "body" or self.ray_pattern.attachment_site_name:
            raise NotImplementedError(
                "visual RayCamera mount noise requires body-aligned attachment without a site"
            )
        attachment_index = self._attachment_body_index
        origins = self._ray_origins
        ray_directions = self._ray_directions
        local_origins = self._local_origins
        local_directions = self._local_directions
        if (
            attachment_index is None
            or origins is None
            or ray_directions is None
            or local_origins is None
            or local_directions is None
        ):
            raise RuntimeError("RayCamera attachment rays are not bound")
        body_rotation = quat_to_mat(pose.quat_w[:, attachment_index])
        camera_origin = pose.pos_w[:, attachment_index] + torch.einsum(
            "bij,j->bi", body_rotation, local_origins[0]
        )
        noisy_origins, noisy_directions = apply_mount_noise(
            camera_origin.unsqueeze(1),
            local_directions,
            body_rotation,
            command.camera_noise,
            command.depth_camera.config.noise,
            command.depth_camera.mount_tilt,
        )
        origins.copy_(noisy_origins)
        ray_directions.copy_(noisy_directions)


class RayCameraExternalRenderer:
    """Trace predicted G1 and parkour poses through the bound RayScan caster.

    ``supports_contiguous_env_start`` is part of the renderer capability
    contract consumed by :class:`VisualParkourMdp`.  This renderer implements
    the fixed-capacity contiguous suffix path and therefore receives the
    suffix-local camera noise and caster-owned result buffer.
    """

    supports_contiguous_env_start = True

    def __init__(self, command: Any, body_pose: G1BodyPose) -> None:
        self.command = command
        self.body_pose = body_pose
        self.terrain_boxes = command.terrain_command.dataset.terrain_boxes
        self.term: Any | None = None
        self._geometry: Any | None = None
        self._physics_sizes: torch.Tensor | None = None
        self._box_geom_indices: tuple[int, ...] = ()
        self._box_scene_indices: tuple[int, ...] = ()
        self._robot_scene_indices: tuple[int, ...] = ()
        self._scene_names: tuple[str, ...] = ()
        self._pose_work_pos: torch.Tensor | None = None
        self._pose_work_quat: torch.Tensor | None = None

    def bind(self, term: Any) -> None:
        """Attach the bound RayScan term and its fixed caster geometry."""
        if self.term is term and self._geometry is not None:
            return
        self.term = term
        state = term._env.backend.get_ray_geometry_state()
        device = term._device
        if term._pose_pos is None or term._pose_quat is None:
            raise RuntimeError("RayScan pose storage is not bound")
        self._pose_work_pos = torch.empty_like(term._pose_pos)
        self._pose_work_quat = torch.empty_like(term._pose_quat)
        self._geometry = {
            "sizes": torch.as_tensor(state.geom_sizes, dtype=torch.float32, device=device).clone(),
            "local_pos": torch.as_tensor(
                state.geom_local_pos, dtype=torch.float32, device=device
            ).clone(),
            "local_quat": torch.as_tensor(
                state.geom_local_quat, dtype=torch.float32, device=device
            ).clone(),
            "enabled": torch.as_tensor(state.geom_enabled, device=device).clone(),
            "mesh_ids": torch.as_tensor(
                state.geom_mesh_ids, dtype=torch.int32, device=device
            ).clone(),
            "names": tuple(state.geom_names),
        }
        self._physics_sizes = self._geometry["sizes"].clone()
        self._scene_names = tuple(term._pose_body_names)
        scene_index = {name: index for index, name in enumerate(self._scene_names)}
        geometry_index = {name: index for index, name in enumerate(self._geometry["names"])}
        robot_indices: list[int] = []
        for body_name in self.body_pose.body_names:
            target = next(
                (
                    scene_index[name]
                    for name in (body_name, f"robot/{body_name}")
                    if name in scene_index
                ),
                None,
            )
            if target is None:
                raise KeyError(f"RayScan scene has no predicted robot body {body_name!r}")
            robot_indices.append(target)
        self._robot_scene_indices = tuple(robot_indices)

        box_scene_indices: list[int] = []
        box_geom_indices: list[int] = []
        for slot in range(self.terrain_boxes.shape[-2]):
            logical = box_name(slot)
            candidates = (logical, f"{logical}/box")
            geom_index = next(
                (geometry_index[name] for name in candidates if name in geometry_index), None
            )
            scene_target = next(
                (scene_index[name] for name in candidates if name in scene_index), None
            )
            if geom_index is None or scene_target is None:
                raise KeyError(f"RayScan scene has no parkour geom {logical!r}")
            box_geom_indices.append(geom_index)
            box_scene_indices.append(scene_target)
        self._box_geom_indices = tuple(box_geom_indices)
        self._box_scene_indices = tuple(box_scene_indices)

    def to(self, device: str | torch.device) -> "RayCameraExternalRenderer":
        """Keep the renderer on the caster's device; cross-device tracing is unsupported."""
        if torch.device(device) != self.body_pose.kinematics.device:
            raise RuntimeError(
                "external RayCamera renderer cannot move away from its caster device"
            )
        return self

    @torch.no_grad()
    def __call__(
        self,
        state: Any,
        terrain_ids: torch.Tensor,
        *,
        env_ids: torch.Tensor | None = None,
        env_start: int | None = None,
        camera_noise: torch.Tensor | None = None,
        copy_result: bool = True,
    ) -> torch.Tensor:
        """Trace predicted state poses without writing them into real physics.

        ``env_start`` identifies a contiguous destination range matching the
        input batch. It lets the fixed visual split use sliced ray buffers and
        skip transforms for non-vision rows. Set ``copy_result=False`` when the
        caller consumes the caster-owned result before the next trace.
        """
        term = self.term
        if term is None or not term._bound or term._caster is None:
            raise RuntimeError("external RayCamera renderer requires a bound real RayScan term")
        if term._pose_pos is None or term._pose_quat is None or not term._pose_body_names:
            raise RuntimeError("RayScan has no bound full-scene pose layout")
        batch = state[0].shape[0]
        capacity = int(term._env.num_envs)
        if env_start is not None:
            if isinstance(env_start, bool) or not isinstance(env_start, int):
                raise TypeError("env_start must be an integer")
            if env_start < 0 or env_start + batch > capacity:
                raise ValueError(
                    f"env_start range [{env_start}, {env_start + batch}) exceeds capacity {capacity}"
                )
        if env_ids is None:
            env_start = 0 if env_start is None else env_start
            env_ids = torch.arange(
                env_start, env_start + batch, dtype=torch.int64, device=state[0].device
            )
        if (
            env_ids.shape != (batch,)
            or env_ids.dtype not in (torch.int32, torch.int64)
            or env_ids.device != state[0].device
        ):
            raise ValueError("env_ids must be one device-local integer id per rendered row")
        if batch > capacity:
            raise ValueError(f"external RayCamera batch {batch} exceeds caster capacity {capacity}")
        row_slice = slice(env_start, env_start + batch) if env_start is not None else None
        if camera_noise is not None and row_slice is None:
            raise ValueError("camera_noise requires a contiguous env_start range")
        if camera_noise is not None and (camera_noise.shape != (batch, 7) or camera_noise.device != state[0].device):
            raise ValueError("camera_noise must have shape (batch, 7) on the renderer device")
        if terrain_ids.shape != (batch,):
            raise ValueError(f"terrain_ids must have shape ({batch},), got {terrain_ids.shape}")
        table_width = self.terrain_boxes.shape[1]
        clip_ids = torch.div(terrain_ids, table_width, rounding_mode="floor")
        variants = terrain_ids.remainder(table_width)
        boxes = self.terrain_boxes[clip_ids, variants]
        if boxes.shape != (batch, self.terrain_boxes.shape[-2], 10):
            raise ValueError("terrain table does not match the RayCamera box pool")

        pose_work_pos, pose_work_quat = self._pose_work_pos, self._pose_work_quat
        geometry = self._geometry
        physics_sizes = self._physics_sizes
        if (
            pose_work_pos is None
            or pose_work_quat is None
            or geometry is None
            or physics_sizes is None
        ):
            raise RuntimeError("RayCamera caster geometry is not bound")
        if row_slice is None:
            pose_work_pos.copy_(term._pose_pos)
            pose_work_quat.copy_(term._pose_quat)
            target_rows = env_ids
            geometry_rows = env_ids
        else:
            pose_work_pos[row_slice].copy_(term._pose_pos[row_slice])
            pose_work_quat[row_slice].copy_(term._pose_quat[row_slice])
            target_rows = row_slice
            geometry_rows = row_slice
        pos_w, quat_w = pose_work_pos, pose_work_quat
        aux_state = torch.cat((state[0], mat_to_quat(state[1])), dim=-1)
        robot_pos, robot_quat = self.body_pose(aux_state, state[4])
        origins = (
            self.command._env_origins[row_slice]
            if row_slice is not None
            else self.command._env_origins[env_ids]
        )
        robot_pos = robot_pos + origins.unsqueeze(1)
        for body_index, target in enumerate(self._robot_scene_indices):
            pos_w[target_rows, target] = robot_pos[..., body_index, :]
            quat_w[target_rows, target] = robot_quat[..., body_index, :]

        for slot, (geom_index, target) in enumerate(
            zip(self._box_geom_indices, self._box_scene_indices, strict=True)
        ):
            pos_w[target_rows, target] = boxes[:, slot, :3] + origins
            quat_w[target_rows, target] = boxes[:, slot, 3:7]
            geometry["sizes"][geometry_rows, geom_index] = 0.5 * boxes[:, slot, 7:10]

        from unisim.perception import RayGeometryTensorView
        from unisim.perception.descriptors import PoseTensorView

        term._caster.update_geometry_tensor(
            RayGeometryTensorView(
                geom_sizes=geometry["sizes"],
                geom_local_pos=geometry["local_pos"],
                geom_local_quat=geometry["local_quat"],
                geom_enabled=geometry["enabled"],
                geom_mesh_ids=geometry["mesh_ids"],
            ),
            refit=False,
        )
        pose = PoseTensorView(self._scene_names, pos_w, quat_w)
        term._caster.update_pose_tensor(pose)
        if row_slice is None:
            term._refresh_attachment_rays(pose)
            ray_origins = term._ray_origins[env_ids]
            ray_directions = term._ray_directions[env_ids]
        else:
            ray_origins, ray_directions = self._refresh_attachment_rays_rows(
                term, pose, row_slice, camera_noise
            )
        try:
            result = term._caster.trace_tensor(
                ray_origins,
                ray_directions,
                term.ray_pattern.max_distance,
                env_ids=env_ids,
                outputs=term._outputs,
                min_distance=term.ray_pattern.min_distance,
                ray_filter=term._ray_filter,
            )
            return result.distance.clone() if copy_result else result.distance
        finally:
            geometry["sizes"][geometry_rows] = physics_sizes[geometry_rows]

    @staticmethod
    def _refresh_attachment_rays_rows(
        term: Any, pose: Any, row_slice: slice, camera_noise: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Refresh only a contiguous range using RayScan's exact transform path."""
        from unisim.perception.descriptors import PoseTensorView

        full_origins = term._ray_origins
        full_directions = term._ray_directions
        if full_origins is None or full_directions is None:
            raise RuntimeError("RayScan attachment ray buffers are not bound")
        command = getattr(term, "_visual_command", None)
        if command is None or not isinstance(command.camera_noise, torch.Tensor):
            raise RuntimeError("RayScan visual command is not bound")
        full_camera_noise = command.camera_noise
        origins, directions = full_origins[row_slice], full_directions[row_slice]
        subset_pose = PoseTensorView(
            pose.body_names, pose.pos_w[row_slice], pose.quat_w[row_slice]
        )
        if camera_noise is None:
            camera_noise = full_camera_noise[row_slice]
        try:
            term._ray_origins, term._ray_directions = origins, directions
            command.camera_noise = camera_noise
            term._refresh_attachment_rays(subset_pose)
        finally:
            term._ray_origins, term._ray_directions = full_origins, full_directions
            command.camera_noise = full_camera_noise
        return origins, directions


def visual_ray_scan(env: Any) -> torch.Tensor:
    """Trace delayed camera rays only for the vision rows."""
    from unilab.managers.manager_base import ManagerTermBaseCfg

    if _RAY_PATTERN is None:
        raise RuntimeError("RayCamera pattern is not configured")
    command = getattr(env, "visual_command", None)
    key = id(env)
    term = _RAY_TERMS.get(key)
    if term is None:
        cfg = ManagerTermBaseCfg(func=_RayCameraRayScan, params={"ray_pattern": _RAY_PATTERN})
        term = _RayCameraRayScan(cfg, env, command)
        _RAY_TERMS[key] = term
    read_plan = getattr(env.scene, "read_plan", None)
    if command is None or read_plan is None or not read_plan.ready:
        return torch.zeros(
            (env.num_envs, _RAY_PATTERN.pattern.ray_count), dtype=torch.float32, device=env.device
        )
    term._visual_command = command
    if not term._bound:
        term.bind_read_phase()
    renderer = command.ray_renderer
    if renderer is None:
        raise RuntimeError("visual RayCamera requires an external renderer")
    renderer.bind(term)
    mdp = cast(VisualParkourMdp, command.mdp)
    start = int(round(env.num_envs * mdp.motion_share))
    if env._learner_owns_goal_collection:
        value = getattr(term, "_learner_zero_ray_distance", None)
        shape = (env.num_envs, _RAY_PATTERN.pattern.ray_count)
        if value is None or value.shape != shape or value.device != env.device:
            value = torch.zeros(shape, dtype=torch.float32, device=env.device)
            term._learner_zero_ray_distance = value
        command.ray_distance = value
        return value
    value = torch.zeros(
        (env.num_envs, _RAY_PATTERN.pattern.ray_count),
        dtype=torch.float32,
        device=env.device,
    )
    if start < env.num_envs:
        aux = command.sensor_aux[start:]
        joint = command.sensor_joint[start:]
        zeros3 = torch.zeros_like(aux[:, :3])
        state = (
            aux[:, :3],
            quat_to_mat(aux[:, 3:7]),
            zeros3,
            zeros3,
            joint,
            torch.zeros_like(joint),
        )
        env_ids = torch.arange(start, env.num_envs, device=env.device)
        value[start:] = renderer(
            state,
            command.terrain_command.terrain_ids[start:],
            env_ids=env_ids,
            env_start=start,
            copy_result=False,
        )
    command.ray_distance = value
    return value


setattr(visual_ray_scan, "reads_full_scene_pose", False)


def build_visual_env_from_hydra(
    terrain_dir: str | Path,
    motion_library: str | Path,
    scene_xml: str | Path,
    mjcf_path: str | Path,
    *,
    num_envs: int = 1,
    backend: str = "mjwarp",
    write_geom_sizes: bool = True,
    scene_mode: str = "single_model",
    ray_camera: bool = True,
    eval_mode: bool = False,
) -> VisualParkourManagerBasedRlEnv:
    """Compose the existing G1 config and construct the visual environment.

    This is the concrete factory used by the generic training CLI. It keeps the
    original YAML/EnvConfigAdapter path while replacing only the visual command,
    scene XML and motion/terrain data paths.
    """
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from unilab.base.config_adapter import EnvConfigAdapter, create_env

    register_visual_env_task(backend)
    task_name = "VisualParkourG1"
    config_dir = (Path.cwd() / "tasks/src/unisupermimic_g1/conf/supermimic").resolve()
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="config")
    OmegaConf.set_struct(cfg, False)
    OmegaConf.update(cfg, "training.sim_backend", backend, merge=False)
    if backend == "mjwarp":
        # Reference parkour contact capacities; the tracking defaults (128/500)
        # overflow under multi-obstacle contacts.
        OmegaConf.update(cfg, "env.mjwarp_nconmax", 320, merge=False)
        OmegaConf.update(cfg, "env.mjwarp_njmax", 600, merge=False)
    if backend != "mjwarp" or write_geom_sizes:
        # Dynamic geometry and the external RayCamera path are not currently
        # supported by the visual autoreset capture route.
        OmegaConf.update(cfg, "env.autoreset_cuda_graph", False, merge=False)
    scene_xml_path, mjcf_path = Path(scene_xml).resolve(), Path(mjcf_path).resolve()
    if scene_mode == "single_model":
        _configure_single_model_scene(cfg, scene_xml_path, mjcf_path)
        use_mocap = True
    elif scene_mode == "composed":
        _configure_composed_scene(cfg, scene_xml_path, mjcf_path)
        use_mocap = False
    else:
        raise ValueError("scene_mode must be 'single_model' or 'composed'")
    if not ray_camera:
        raise ValueError("RayCamera is the only supported visual depth source")
    if ray_camera:
        from unilab.envs.mdp import RayCameraPatternCfg, RayPatternCfg

        global _RAY_PATTERN
        ray_distance_limit = max_ray_distance(58, 87, 47.464, 53.465, 43.5, 28.0, 3.0)
        _RAY_PATTERN = RayPatternCfg(
            entity_name="robot",
            pattern=RayCameraPatternCfg(
                width=87,
                height=58,
                fx=47.464,
                fy=53.465,
                cx=43.5,
                cy=28.0,
                forward=(math.cos(math.radians(27.0)), 0.0, -math.sin(math.radians(27.0))),
                up=(math.sin(math.radians(27.0)), 0.0, math.cos(math.radians(27.0))),
            ),
            max_distance=ray_distance_limit,
            min_distance=0.0,
            attachment_body_name="torso_link",
            excluded_body_names=("robot/torso_link" if scene_mode == "composed" else "torso_link",),
            alignment="body",
            caster="uniray",
            sensor_offset=(0.01, 0.01, 0.44),
            sync_geometry=True,
        )
        ray_group = {
            "terms": {
                "depth": {
                    "func": "unisupermimic_g1.visual.unilab_env.visual_ray_scan",
                    "params": {},
                }
            },
            "concatenate_terms": True,
        }
        existing_observations = {
            key: cfg.env.observations[key] for key in cfg.env.observations.keys()
        }
        OmegaConf.update(
            cfg,
            "env.observations",
            {"ray_camera": ray_group, **existing_observations},
            merge=False,
        )
    motion = {
        "_target_": "unisupermimic_g1.visual.unilab_env.VisualParkourCommandCfg",
        "motion_files": [str(Path(motion_library).resolve())],
        "terrain_dir": str(Path(terrain_dir).resolve()),
        "mjcf_path": str(Path(mjcf_path).resolve()),
        "goal_frames": 1,
        "history_length": 10,
        "compile": False,
        "context_dim": 33,
        "write_geom_sizes": write_geom_sizes,
        "use_mocap": use_mocap,
        "eval_mode": eval_mode,
        "reset_noise": not eval_mode,
    }
    OmegaConf.update(cfg, "env.commands.motion", motion, merge=False)
    override = EnvConfigAdapter(cfg, root_dir=Path.cwd()).build_task_env_cfg_override()
    OmegaConf.update(cfg, "training.task_name", task_name, merge=False)
    return cast(
        VisualParkourManagerBasedRlEnv,
        create_env(cfg, num_envs=num_envs, env_cfg_override=override, task_name=task_name),
    )


def build_visual_env_from_config(
    cfg: Any,
    *,
    num_envs: int,
    backend: str | None = None,
    eval_mode: bool = False,
    learner_device: str | None = None,
) -> VisualParkourManagerBasedRlEnv:
    """Build the visual environment from the selected shared Hydra task config."""
    from omegaconf import OmegaConf
    from unilab.base.config_adapter import EnvConfigAdapter, create_env
    from unilab.base.process_device import apply_collector_tensor_device_override
    from unilab.training.tensor_runtime import select_collector_tensor_device

    from unisupermimic_g1.asset_paths import (
        missing_mjcf_mesh_files,
        resolve_visual_mjcf_path,
        resolve_visual_scene_path,
    )

    backend = backend or str(cfg.training.sim_backend)
    register_visual_env_task(backend)
    task_name = "VisualParkourG1"
    OmegaConf.set_struct(cfg, False)
    OmegaConf.update(cfg, "training.task_name", task_name, merge=False)
    OmegaConf.update(cfg, "training.sim_backend", backend, merge=False)

    motion = OmegaConf.to_container(cfg.env.commands.motion, resolve=True)
    if not isinstance(motion, dict):
        raise TypeError("env.commands.motion must resolve to a mapping")
    motion_files = motion.get("motion_files")
    if not isinstance(motion_files, list) or len(motion_files) != 1:
        raise ValueError("visual parkour requires one packed motion library in motion_files")
    root = Path.cwd()

    def resolve_data_path(value: str | Path) -> str:
        path = Path(value).expanduser()
        return str((root / path).resolve() if not path.is_absolute() else path.resolve())

    scene_xml = Path(resolve_visual_scene_path(str(cfg.env.scene.model_file))).resolve()
    mjcf_path = Path(resolve_visual_mjcf_path(str(motion.get("mjcf_path", "")))).resolve()
    missing_meshes = missing_mjcf_mesh_files(mjcf_path)
    if missing_meshes:
        raise FileNotFoundError(
            "visual G1 MJCF is missing mesh files: "
            + ", ".join(str(path) for path in missing_meshes)
            + "; run `uv run unisupermimic-prepare robot`"
        )
    terrain_dir = Path(resolve_data_path(motion.get("terrain_dir", "")))
    motion_library = Path(resolve_data_path(motion_files[0]))
    if backend == "mjwarp":
        # Parkour contacts need larger capacities than the tracking task defaults.
        OmegaConf.update(cfg, "env.mjwarp_nconmax", 320, merge=False)
        OmegaConf.update(cfg, "env.mjwarp_njmax", 600, merge=False)
    if backend != "mjwarp" or bool(motion.get("write_geom_sizes", True)):
        # Dynamic geometry and the external RayCamera path are not currently
        # supported by the visual autoreset capture route.
        OmegaConf.update(cfg, "env.autoreset_cuda_graph", False, merge=False)

    _configure_single_model_scene(cfg, scene_xml, mjcf_path)
    if not bool(motion.get("ray_camera", True)):
        raise ValueError("RayCamera is the only supported visual depth source")
    from unilab.envs.mdp import RayCameraPatternCfg, RayPatternCfg

    global _RAY_PATTERN
    ray_distance_limit = max_ray_distance(58, 87, 47.464, 53.465, 43.5, 28.0, 3.0)
    _RAY_PATTERN = RayPatternCfg(
        entity_name="robot",
        pattern=RayCameraPatternCfg(
            width=87,
            height=58,
            fx=47.464,
            fy=53.465,
            cx=43.5,
            cy=28.0,
            forward=(math.cos(math.radians(27.0)), 0.0, -math.sin(math.radians(27.0))),
            up=(math.sin(math.radians(27.0)), 0.0, math.cos(math.radians(27.0))),
        ),
        max_distance=ray_distance_limit,
        min_distance=0.0,
        attachment_body_name="torso_link",
        excluded_body_names=("torso_link",),
        alignment="body",
        caster="uniray",
        sensor_offset=(0.01, 0.01, 0.44),
        sync_geometry=True,
    )
    ray_group = {
        "terms": {
            "depth": {
                "func": "unisupermimic_g1.visual.unilab_env.visual_ray_scan",
                "params": {},
            }
        },
        "concatenate_terms": True,
    }
    observations = {key: cfg.env.observations[key] for key in cfg.env.observations.keys()}
    OmegaConf.update(
        cfg, "env.observations", {"ray_camera": ray_group, **observations}, merge=False
    )
    motion.update(
        {
            "motion_files": [str(motion_library)],
            "terrain_dir": str(terrain_dir),
            "mjcf_path": str(mjcf_path),
            "goal_frames": 1,
            "history_length": 10,
            "compile": False,
            "context_dim": 33,
            "eval_mode": eval_mode,
            "reset_noise": not eval_mode,
            "write_geom_sizes": bool(motion.get("write_geom_sizes", True)),
            "use_mocap": True,
        }
    )
    OmegaConf.update(cfg, "env.commands.motion", motion, merge=False)
    override = EnvConfigAdapter(cfg, root_dir=root).build_task_env_cfg_override()
    override = apply_collector_tensor_device_override(
        override,
        backend,
        collector_tensor_device=select_collector_tensor_device(cfg),
        learner_device=learner_device,
    )
    return cast(
        VisualParkourManagerBasedRlEnv,
        create_env(cfg, num_envs=num_envs, env_cfg_override=override, task_name=task_name),
    )


def _rotation_to_quat(rotation: torch.Tensor) -> torch.Tensor:
    from unisupermimic.contracts.geometry import mat_to_quat

    return mat_to_quat(rotation)


def _build_probe_from_command(
    command: VisualParkourCommand, body_pose: G1BodyPose, terrain_table: torch.Tensor
) -> TerrainProbe:
    # The adapter's MJCF discovery is intentionally kept in ``adapters.g1``;
    # this helper is a placeholder for the selected collision probe table.
    from .adapters.g1 import build_g1_terrain_probe

    return build_g1_terrain_probe(command.cfg.mjcf_path, terrain_table, command._device)


# Imported late to keep the module's configuration constants close to its use.
from unisupermimic_g1.motion import CONTROL_DT

__all__ = [
    "VisualParkourCommand",
    "VisualParkourCommandCfg",
    "VisualParkourManagerBasedRlEnv",
    "make_visual_env",
    "register_visual_env_task",
]
