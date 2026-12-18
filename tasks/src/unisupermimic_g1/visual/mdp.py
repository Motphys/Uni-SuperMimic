"""SuperVisualMimic MDP: packed motion/depth goals and terrain-aware model inputs."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from typing import Protocol, cast

import torch

from unisupermimic.contracts import TensorSpec
from unisupermimic.contracts.codec import (
    FloatingBaseCodec,
    FloatingBaseState,
    invariant_features,
)
from unisupermimic.contracts.geometry import mat_to_quat, quat_to_mat

from ..kinematics import G1Kinematics
from ..mdp import HISTORY_LENGTH, MDP, NUM_J, RewardCfg
from ..robot import G1_JOINT_NAMES, action_scale
from .motion import COMMAND_DIM, GOAL_DIM, VisualMotionLib

SENSOR_HISTORY_LENGTH = 5
SENSOR_POSE_DIM = 7 + NUM_J
CAMERA_NOISE_DIM = 7
DEPTH_DIM = 58 * 87
VISION_GOAL_DIM = DEPTH_DIM + COMMAND_DIM
PACKED_GOAL_DIM = GOAL_DIM + VISION_GOAL_DIM
TERRAIN_PROBE_DIM = 48 * 4
ROOT_FAR_THRESHOLD = 1.0


class DepthSensor(Protocol):
    """The camera interface consumed by :class:`VisualMDP`."""

    def __call__(
        self,
        aux_state: torch.Tensor,
        joint_pos: torch.Tensor,
        terrain_ids: torch.Tensor,
        episode_noise: torch.Tensor,
        update_geometry: bool = True,
    ) -> torch.Tensor: ...


class TerrainSensor(Protocol):
    """The 48-point terrain-probe interface consumed by :class:`VisualMDP`."""

    def __call__(
        self,
        aux_state: torch.Tensor,
        joint_pos: torch.Tensor,
        terrain_ids: torch.Tensor,
    ) -> torch.Tensor: ...


class BodyPoseAdapter:
    """Convert floating-root/joint states to world and all-G1-body poses."""

    def __init__(self, kin: G1Kinematics):
        self.kin = kin
        self.body_names = ("world", *kin.body_names)

    def __call__(
        self, aux_state: torch.Tensor, joint_pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zeros3 = torch.zeros_like(aux_state[..., :3])
        zeros_j = torch.zeros_like(joint_pos)
        position, rotation, _, _ = self.kin.forward(
            aux_state[..., :3],
            quat_to_mat(aux_state[..., 3:7]),
            zeros3,
            zeros3,
            joint_pos,
            zeros_j,
            all_bodies=True,
        )
        quaternion = mat_to_quat(rotation)
        world_p = torch.zeros_like(aux_state[..., :3]).unsqueeze(-2)
        world_q = torch.zeros_like(aux_state[..., 3:7]).unsqueeze(-2)
        world_q[..., 0] = 1.0
        return (
            torch.cat((world_p, position), dim=-2),
            torch.cat((world_q, quaternion), dim=-2),
        )


CameraFactory = Callable[[torch.Tensor, Sequence[str]], DepthSensor]


class UniRayDepthAdapter(DepthSensor):
    """Adapt fixed-batch UniRay cameras to root/joint goals of any batch size."""

    def __init__(
        self,
        kin: G1Kinematics,
        motion: VisualMotionLib,
        camera_factory: CameraFactory,
    ):
        self.body_pose = BodyPoseAdapter(kin)
        self.motion = motion
        self.camera_factory = camera_factory
        self._cameras: dict[int, DepthSensor] = {}
        self._terrain_versions: dict[int, tuple[int, int]] = {}

    def __call__(
        self,
        aux_state: torch.Tensor,
        joint_pos: torch.Tensor,
        terrain_ids: torch.Tensor,
        episode_noise: torch.Tensor,
        update_geometry: bool = True,
    ) -> torch.Tensor:
        boxes = self.motion.terrain_table[terrain_ids]
        batch_size = boxes.shape[0]
        camera = self._cameras.get(batch_size)
        if camera is None:
            camera = self.camera_factory(boxes, self.body_pose.body_names)
            self._cameras[batch_size] = camera
        body_pos, body_quat = self.body_pose(aux_state, joint_pos)
        inference = torch.is_inference(terrain_ids)
        version = (id(terrain_ids), -1 if inference else terrain_ids._version)
        # Inference tensors have no version counter: their identity is the cache
        # key, so a caller changing terrain contents must provide a new tensor.
        geometry_changed = update_geometry and self._terrain_versions.get(batch_size) != version
        self._terrain_versions[batch_size] = version
        return camera(body_pos, body_quat, boxes, episode_noise, update_geometry=geometry_changed)

    def rebind(
        self,
        kin: G1Kinematics,
        motion: VisualMotionLib,
        device: torch.device,
    ) -> UniRayDepthAdapter:
        """Return an empty camera cache bound to a learner copy's device."""
        del device
        return type(self)(kin, motion, self.camera_factory)

    def close(self) -> None:
        """Close every cached camera; repeated closes are harmless."""
        for camera in self._cameras.values():
            close = getattr(camera, "close", None)
            if close is not None:
                close()
        self._cameras.clear()
        self._terrain_versions.clear()


class AllBodyTerrainProbe(Protocol):
    """The analytic probe's native all-body interface."""

    def __call__(
        self,
        body_pos: torch.Tensor,
        body_quat: torch.Tensor,
        boxes: torch.Tensor,
        root_quat: torch.Tensor,
    ) -> torch.Tensor: ...


class BoxTerrainProbeAdapter(TerrainSensor):
    """Adapt the analytic all-body TerrainProbe to root/joint MDP states."""

    def __init__(
        self,
        kin: G1Kinematics,
        motion: VisualMotionLib,
        probe: AllBodyTerrainProbe,
    ):
        self.body_pose = BodyPoseAdapter(kin)
        self.motion = motion
        self.probe = probe

    def __call__(
        self,
        aux_state: torch.Tensor,
        joint_pos: torch.Tensor,
        terrain_ids: torch.Tensor,
    ) -> torch.Tensor:
        body_pos, body_quat = self.body_pose(aux_state, joint_pos)
        boxes = self.motion.terrain_table[terrain_ids]
        return self.probe(body_pos, body_quat, boxes, aux_state[..., 3:7])

    def rebind(
        self,
        kin: G1Kinematics,
        motion: VisualMotionLib,
        device: torch.device,
    ) -> BoxTerrainProbeAdapter:
        """Return a probe copy on the learner copy's device."""
        probe = self.probe
        move = getattr(probe, "to", None)
        if move is not None:
            probe = copy.deepcopy(probe)
            probe = move(device)
        return type(self)(kin, motion, probe)


def state_sensor_pose(state: FloatingBaseState) -> torch.Tensor:
    """Return ``[root position, root wxyz quaternion, joint positions]``."""
    position, rotation, _, _, joint_pos, _ = state
    return torch.cat((position, mat_to_quat(rotation), joint_pos), dim=-1)


def advance_sensor_history(history: torch.Tensor, state: FloatingBaseState) -> torch.Tensor:
    """Append the landing pose, keeping five chronological frames with the newest last."""
    return torch.cat((history[..., 1:, :], state_sensor_pose(state).unsqueeze(-2)), dim=-2)


def select_lagged_pose(history: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
    """Select per-row poses from a five-frame history; lag zero is the newest frame."""
    if history.ndim != 3 or history.shape[1:] != (SENSOR_HISTORY_LENGTH, SENSOR_POSE_DIM):
        raise ValueError(f"sensor_pose must have shape (batch, 5, 36), got {tuple(history.shape)}")
    if lag.shape != history.shape[:1] or lag.dtype not in (torch.int32, torch.int64):
        raise ValueError("depth lag must be one integer per batch row")
    rows = torch.arange(history.shape[0], device=history.device)
    indices = SENSOR_HISTORY_LENGTH - 1 - lag
    return history[rows, indices]


class VisualMDP(MDP):
    """G1 SuperMimic heads extended with delayed depth and box-terrain features."""

    aux_advance_reads_step = True
    reward_per_step = True
    critic_features_per_step = True
    wm_normalize_state_action_only = True
    goal_dim = PACKED_GOAL_DIM
    motion: VisualMotionLib
    STEP_PATH_FUNCTIONS = (
        "observe",
        "real_observation",
        "reward",
        "termination",
        "add_noise",
        "normalize_context",
    )

    def __init__(
        self,
        kin: G1Kinematics,
        motion: VisualMotionLib,
        default_q: torch.Tensor,
        codec: FloatingBaseCodec,
        cfg: RewardCfg | None = None,
        goal_frames: int = 10,
        history_length: int = HISTORY_LENGTH,
        *,
        camera: DepthSensor,
        terrain_probe: TerrainSensor,
        motion_share: float = 0.5,
        depth_lag: tuple[int, int] = (3, 4),
    ):
        if goal_frames != 10:
            raise ValueError(f"SuperVisualMimic requires goal_frames=10, got {goal_frames}")
        super().__init__(kin, motion, default_q, codec, cfg, goal_frames, history_length)
        self.action_scale = default_q.new_tensor([action_scale(name) for name in G1_JOINT_NAMES])
        if isinstance(motion_share, bool) or not 0.0 <= float(motion_share) <= 1.0:
            raise ValueError(f"motion_share must be in [0, 1], got {motion_share}")
        low, high = depth_lag
        if (
            isinstance(low, bool)
            or isinstance(high, bool)
            or not isinstance(low, int)
            or not isinstance(high, int)
            or not 0 <= low <= high < SENSOR_HISTORY_LENGTH
        ):
            raise ValueError(f"depth_lag must be an inclusive range within [0, 4], got {depth_lag}")
        self.motion_share = float(motion_share)
        self.depth_lag = depth_lag
        self.camera = camera
        self.terrain_probe = terrain_probe
        self.goal_dim = PACKED_GOAL_DIM
        self.goal_frames = 10

    @staticmethod
    def visual_aux(
        frames: torch.Tensor,
        terrain_id: torch.Tensor,
        sensor_pose: torch.Tensor,
        camera_noise: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Build one visual-task auxiliary record."""
        return {
            "f": frames,
            "terrain_id": terrain_id,
            "sensor_pose": sensor_pose,
            "camera_noise": camera_noise,
        }

    @property
    def aux_schema(self) -> dict[str, TensorSpec]:
        return {
            "f": TensorSpec((), torch.int64),
            "terrain_id": TensorSpec((), torch.int64),
            "sensor_pose": TensorSpec((SENSOR_HISTORY_LENGTH, SENSOR_POSE_DIM), torch.float32),
            "camera_noise": TensorSpec((CAMERA_NOISE_DIM,), torch.float32),
        }

    def real_observation(
        self,
        state: FloatingBaseState,
        previous_action: torch.Tensor | None,
        context: torch.Tensor,
        aux: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Add encoder bias only to the real sensor observation, never to imagination."""
        position, rotation, linear_velocity, angular_velocity, joint_pos, joint_vel = state
        biased = (
            position,
            rotation,
            linear_velocity,
            angular_velocity,
            joint_pos + context[..., 1:30],
            joint_vel,
        )
        return self.observe(biased, previous_action, context, aux)

    def advance_aux(  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        aux: dict[str, torch.Tensor],
        *,
        next_state: FloatingBaseState,
        action: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Advance the reference and sensor history from the imagined landing state."""
        del action
        frames = aux["f"]
        clip_end = self.motion.clip_end[self.motion.clip_id[frames]]
        return {
            "f": torch.minimum(frames + 1, clip_end),
            "terrain_id": aux["terrain_id"],
            "sensor_pose": advance_sensor_history(aux["sensor_pose"], next_state),
            "camera_noise": aux["camera_noise"],
        }

    def _motion_goal(self, state: FloatingBaseState, frames: torch.Tensor) -> torch.Tensor:
        return self.motion.motion_goal(frames, state[0], mat_to_quat(state[1]))

    def _vision_goal(self, state: FloatingBaseState, aux: dict[str, torch.Tensor]) -> torch.Tensor:
        del state
        frames = aux["f"]
        batch_size = frames.shape[0]
        vision_start = int(round(batch_size * self.motion_share))
        before = frames.new_zeros((vision_start, VISION_GOAL_DIM), dtype=torch.float32)
        if vision_start == batch_size:
            return before
        low, high = self.depth_lag
        lag = torch.randint(
            low,
            high + 1,
            (batch_size - vision_start,),
            device=frames.device,
        )
        seen = select_lagged_pose(aux["sensor_pose"][vision_start:], lag)
        depth = self.camera(
            seen[..., :7],
            seen[..., 7:],
            aux["terrain_id"][vision_start:],
            aux["camera_noise"][vision_start:],
        )
        expected = (batch_size - vision_start, DEPTH_DIM)
        if tuple(depth.shape) != expected:
            raise ValueError(f"depth camera must return {expected}, got {tuple(depth.shape)}")
        command = self.motion.command[frames[vision_start:]]
        return torch.cat((before, torch.cat((depth, command), dim=-1)), dim=0)

    def goal(self, state: FloatingBaseState, aux: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return ``motion(670) || depth(5046)+command(15)`` for every batch row.

        Motion goals are computed for all rows. Depth is evaluated only on the
        contiguous vision slot after ``round(batch * motion_share)`` and is zero
        on motion rows; the direction command always comes from the current frame.
        """
        motion_goal = self._motion_goal(state, aux["f"])
        aux["_motion_goal"] = motion_goal
        return torch.cat((motion_goal, self._vision_goal(state, aux)), -1)

    def _probes(self, state: FloatingBaseState, aux: dict[str, torch.Tensor]) -> torch.Tensor:
        pose = state_sensor_pose(state)
        probes = self.terrain_probe(pose[..., :7], pose[..., 7:], aux["terrain_id"])
        if probes.shape[-1] != TERRAIN_PROBE_DIM:
            raise ValueError(f"terrain probe must return 192 features, got {tuple(probes.shape)}")
        return probes

    def wm_normalizer_features(
        self,
        state: FloatingBaseState,
        action: torch.Tensor,
        normalized_context: torch.Tensor | None,
        aux: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Return only state/action statistics inputs, without evaluating terrain probes."""
        processed_action = self.default_q + self.action_scale * action
        features = super().wm_features(state, processed_action, normalized_context, aux)
        return features[..., : self.codec.feature_dim + self.codec.action_dim]

    def wm_features(
        self,
        state: FloatingBaseState,
        action: torch.Tensor,
        normalized_context: torch.Tensor | None,
        aux: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Use the bias-free processed action and append differentiable terrain probes."""
        processed_action = self.default_q + self.action_scale * action
        probes = self._probes(state, aux)
        motion_goal = aux.get("_motion_goal")
        if motion_goal is None:
            motion_goal = self._motion_goal(state, aux["f"])
        self._last_critic_features = torch.cat(
            (
                invariant_features(state),
                motion_goal,
                cast(torch.Tensor, normalized_context),
                probes,
            ),
            -1,
        )
        return torch.cat(
            (
                super().wm_features(state, processed_action, normalized_context, aux),
                probes,
            ),
            -1,
        )

    @property
    def last_critic_features(self) -> torch.Tensor:
        """Return the critic input already computed by the latest world-model step."""
        return self._last_critic_features

    def critic_features(
        self,
        state: FloatingBaseState,
        aux: dict[str, torch.Tensor],
        normalized_context: torch.Tensor,
    ) -> torch.Tensor:
        """Return invariant state, strided motion goal, context, and terrain probes."""
        motion_goal = aux.get("_motion_goal")
        if motion_goal is None:
            motion_goal = self._motion_goal(state, aux["f"])
        return torch.cat(
            (
                invariant_features(state),
                motion_goal,
                normalized_context,
                self._probes(state, aux),
            ),
            -1,
        )

    def termination(self, state: FloatingBaseState, aux: dict[str, torch.Tensor]) -> torch.Tensor:
        """Add a one-metre 3D root/reference divergence to the base termination."""
        position = state[0]
        reference = self.motion.ref_state(aux["f"])[0]
        far = (reference - position).norm(dim=-1) > ROOT_FAR_THRESHOLD
        return super().termination(state, aux) | far

    def soft_termination(  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        state: FloatingBaseState,
        aux: dict[str, torch.Tensor],
        temperature: float = 0.05,
    ) -> torch.Tensor:
        """Apply one sigmoid to the largest normalized height, tilt, and far error."""
        position, rotation = state[0], state[1]
        ref_p, ref_R = self.motion.ref_state(aux["f"])[:2]
        height = (ref_p[..., 2] - position[..., 2]).abs() / self.cfg.term_height
        tilt = (ref_R[..., 2, 2] - rotation[..., 2, 2]).abs() / self.cfg.term_tilt
        far = (ref_p - position).norm(dim=-1) / ROOT_FAR_THRESHOLD
        normalized_error = torch.maximum(torch.maximum(height, tilt), far)
        return torch.sigmoid((normalized_error - 1.0) / temperature)

    def normalize_context(self, context: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (
                (context[..., :1] - 0.75) / 0.45,
                context[..., 1:30] / 0.01,
                context[..., 30:31] / 0.025,
                context[..., 31:33] / 0.05,
            ),
            -1,
        )

    def valid_imagination_start(
        self, state: FloatingBaseState, aux: dict[str, torch.Tensor], horizon: int
    ) -> torch.Tensor:
        """Allow starts at clip tails; :meth:`advance_aux` holds their last frame."""
        del state, horizon
        return torch.ones_like(aux["f"], dtype=torch.bool)

    def _copy_on(self, device: torch.device) -> VisualMDP:
        new = cast(VisualMDP, super()._copy_on(device))
        new.action_scale = self.action_scale.to(device)
        for name in ("camera", "terrain_probe"):
            module = getattr(self, name)
            rebind = getattr(module, "rebind", None)
            if rebind is not None:
                module = rebind(new.kin, new.motion, device)
            elif hasattr(module, "to"):
                module = copy.deepcopy(module).to(device)
            setattr(new, name, module)
        return new

    def close(self) -> None:
        """Release sensor resources owned by the environment-side MDP."""
        close = getattr(self.camera, "close", None)
        if close is not None:
            close()


__all__ = [
    "CAMERA_NOISE_DIM",
    "DEPTH_DIM",
    "PACKED_GOAL_DIM",
    "ROOT_FAR_THRESHOLD",
    "SENSOR_HISTORY_LENGTH",
    "SENSOR_POSE_DIM",
    "TERRAIN_PROBE_DIM",
    "VISION_GOAL_DIM",
    "BodyPoseAdapter",
    "BoxTerrainProbeAdapter",
    "UniRayDepthAdapter",
    "VisualMDP",
    "advance_sensor_history",
    "select_lagged_pose",
    "state_sensor_pose",
]
