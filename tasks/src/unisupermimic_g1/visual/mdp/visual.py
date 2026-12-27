"""Task heads that connect the visual parkour data contracts to the generic learner."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import torch

from unisupermimic.contracts import MdpBase, TensorSpec
from unisupermimic.contracts.codec import FloatingBaseState
from unisupermimic.contracts.geometry import mat_to_6d, matmul, matvec, quat_to_mat
from unisupermimic_g1.robot import G1_JOINT_NAMES
from unisupermimic_g1.robot import action_scale as joint_action_scale

from ..codec import GenCoordCodec
from ..perception.ray_camera import RayCameraDepth
from ..terrain.probe import TerrainProbe

NUM_JOINTS = 29
DIRECTION_DIM = 15
CAMERA_NOISE_DIM = 7
SENSOR_LAG = (3, 4)
SENSOR_HISTORY_LENGTH = SENSOR_LAG[1] + 1
SIM_CONTEXT_DIM = 33
REFERENCE_FRAMES = 10
REFERENCE_STRIDE = 5
REFERENCE_FRAME_DIM = 2 * NUM_JOINTS + 3 + 6
REFERENCE_GOAL_DIM = REFERENCE_FRAMES * REFERENCE_FRAME_DIM
ANCHOR_FAR_THRESHOLD = 1.0
TERMINATION_SOFTNESS = 0.02


class VisualParkourMdp(MdpBase):
    """G1 visual task heads with a real-physics RayCamera depth input.

    The environment owns reset and physics writes. It publishes ``f``,
    ``terrain_id``, the episode camera noise and the lagged sensor state as aux
    tensors. RayScan depth is deliberately not part of the transition carrier:
    imagined goals use the explicitly bound external RayCamera caster, while
    offline goals without that caster fail closed.
    """

    uses_previous_action = True
    aux_advance_reads_step = True
    # Geometry-heavy heads keep their per-step working set fixed instead of
    # flattening horizon * batch, and publish WM-computed critic features for reuse.
    # Per-step geometry avoids giant horizon-flattened work only after Inductor
    # can fuse the static loop; eager mode keeps its faster vectorized heads.
    reward_per_step = True
    critic_features_per_step = True
    per_step_heads_require_compile = True
    context_dim = SIM_CONTEXT_DIM
    obs_dim = 6 + 2 * NUM_JOINTS + NUM_JOINTS
    history_length = 10
    max_step_reward = 1.0

    def __init__(
        self,
        codec: GenCoordCodec,
        directions: torch.Tensor,
        depth: RayCameraDepth,
        terrain_probe: TerrainProbe | None = None,
        default_joint_pos: torch.Tensor | None = None,
        tracking_mdp: Any | None = None,
        action_scale: torch.Tensor | None = None,
        motion_share: float = 0.5,
        ray_renderer: Any | None = None,
    ) -> None:
        if directions.ndim != 2 or directions.shape[-1] != DIRECTION_DIM:
            raise ValueError("directions must have shape (frames, 15)")
        if codec.num_joints != NUM_JOINTS:
            raise ValueError("VisualParkourMdp currently targets the 29-DoF G1")
        self.codec = codec
        self.directions = directions
        self.depth = depth
        self.ray_renderer = ray_renderer
        self.terrain_probe = terrain_probe
        self.tracking_mdp = tracking_mdp
        if tracking_mdp is not None:
            if int(tracking_mdp.context_dim) != SIM_CONTEXT_DIM:
                raise ValueError(f"tracking MDP must use context_dim={SIM_CONTEXT_DIM}")
            self.max_step_reward = float(tracking_mdp.max_step_reward)
        self.default_joint_pos = (
            torch.zeros(NUM_JOINTS, device=directions.device)
            if default_joint_pos is None
            else default_joint_pos
        )
        if self.default_joint_pos.shape != (NUM_JOINTS,):
            raise ValueError("default_joint_pos must have shape (29,)")
        if action_scale is None:
            action_scale = torch.tensor(
                [joint_action_scale(name) for name in G1_JOINT_NAMES],
                dtype=self.default_joint_pos.dtype,
                device=self.default_joint_pos.device,
            )
        if action_scale.shape != (NUM_JOINTS,):
            raise ValueError("action_scale must have shape (29,)")
        self.action_scale = action_scale
        if isinstance(motion_share, bool) or not 0.0 <= float(motion_share) <= 1.0:
            raise ValueError("motion_share must be in [0, 1]")
        self.motion_share = float(motion_share)
        self._goal_depth_buffer: torch.Tensor | None = None
        self._goal_depth_buffer_signature: (
            tuple[int, int, torch.device, torch.dtype, int] | None
        ) = None
        self._last_critic_features: torch.Tensor | None = None
        self._publish_critic_features = True
        self._manager_reward_fn: Any | None = None
        self._manager_termination_fn: Any | None = None
        vision_dim = int(getattr(depth, "num_pixels", 0)) + DIRECTION_DIM
        if vision_dim <= DIRECTION_DIM:
            raise ValueError("depth backend must expose num_pixels")
        self.goal_dim = REFERENCE_GOAL_DIM + vision_dim

    @property
    def aux_schema(self) -> Mapping[str, TensorSpec]:
        return {
            "f": TensorSpec((), torch.int64),
            "terrain_id": TensorSpec((), torch.int64),
            "camera_noise": TensorSpec((CAMERA_NOISE_DIM,), torch.float32),
            "sensor_aux": TensorSpec((7,), torch.float32),
            "sensor_joint": TensorSpec((NUM_JOINTS,), torch.float32),
            "sensor_aux_history": TensorSpec((SENSOR_HISTORY_LENGTH, 7), torch.float32),
            "sensor_joint_history": TensorSpec((SENSOR_HISTORY_LENGTH, NUM_JOINTS), torch.float32),
        }

    def advance_aux(self, aux: Mapping[str, torch.Tensor], **step: Any) -> dict[str, torch.Tensor]:
        """Advance frame and refresh imagined lagged sensor state from landing state."""
        if "next_state" not in step:
            raise ValueError("VisualParkourMdp.advance_aux needs next_state")
        next_state: FloatingBaseState = step["next_state"]
        next_frame = aux["f"] + 1
        if self.tracking_mdp is not None:
            motion = self.tracking_mdp.motion
            clip_end = motion.clip_end[motion.clip_id[aux["f"]]]
            next_frame = torch.minimum(next_frame, clip_end)
        else:
            next_frame = next_frame.clamp(max=self.directions.shape[0] - 1)
        next_sensor_aux = torch.cat(
            (next_state[0], self._rotation_to_quat(next_state[1])), dim=-1
        ).detach()
        next_sensor_joint = next_state[4].detach()
        aux_history = torch.cat(
            (aux["sensor_aux_history"][..., 1:, :], next_sensor_aux.unsqueeze(-2)), dim=-2
        )
        joint_history = torch.cat(
            (aux["sensor_joint_history"][..., 1:, :], next_sensor_joint.unsqueeze(-2)), dim=-2
        )
        return {
            **dict(aux),
            "f": next_frame,
            "sensor_aux": next_sensor_aux,
            "sensor_joint": next_sensor_joint,
            "sensor_aux_history": aux_history,
            "sensor_joint_history": joint_history,
        }

    def observe(
        self,
        state: FloatingBaseState,
        previous_action: torch.Tensor | None,
        context: Any,
        aux: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        del context, aux
        if previous_action is None:
            raise ValueError("visual parkour observation requires previous_action")
        _, rotation, _, angular_velocity, joint_pos, joint_vel = state
        gravity = -rotation[..., 2, :]
        angular_body = matvec(rotation.transpose(-1, -2), angular_velocity)
        return torch.cat(
            (gravity, angular_body, joint_pos - self.default_joint_pos, joint_vel, previous_action),
            -1,
        )

    def add_noise(self, obs: torch.Tensor) -> torch.Tensor:
        if self.tracking_mdp is not None:
            return self.tracking_mdp.add_noise(obs)
        return obs

    def goal(self, state: FloatingBaseState, aux: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Return motion references and depth for the contiguous vision rows."""
        batch = aux["f"].shape[0]
        vision_start = int(round(batch * self.motion_share))
        ray_distance = aux.get("ray_distance")
        depth_signature = (
            batch,
            int(self.depth.num_pixels),
            state[0].device,
            state[0].dtype,
            vision_start,
        )
        if self._goal_depth_buffer_signature != depth_signature:
            self._goal_depth_buffer = state[0].new_zeros(batch, int(self.depth.num_pixels))
            self._goal_depth_buffer_signature = depth_signature
        depth = self._goal_depth_buffer
        assert depth is not None
        if vision_start < batch:
            if ray_distance is None:
                if self.ray_renderer is None:
                    raise RuntimeError("visual goal rows require an external RayCamera renderer")
                vision_state = self._delayed_sensor_state(aux, vision_start)
                env_ids = torch.arange(vision_start, batch, device=aux["f"].device)
                if getattr(self.ray_renderer, "supports_contiguous_env_start", False):
                    vision_distance = self.ray_renderer(
                        vision_state,
                        aux["terrain_id"][vision_start:],
                        env_start=vision_start,
                        camera_noise=aux["camera_noise"][vision_start:],
                        copy_result=False,
                    )
                else:
                    vision_distance = self.ray_renderer(
                        vision_state,
                        aux["terrain_id"][vision_start:],
                        env_ids=env_ids,
                        env_start=vision_start,
                        camera_noise=aux["camera_noise"][vision_start:],
                        copy_result=False,
                    )
            else:
                vision_distance = ray_distance[vision_start:]
            depth[vision_start:] = self.depth.process_suffix(
                vision_distance, aux["camera_noise"], start=vision_start
            )
        direction = self.directions.to(depth.device)[aux["f"]]
        return torch.cat((self._reference_goal(state, aux["f"]), depth, direction), -1)

    def _delayed_sensor_state(
        self, aux: Mapping[str, torch.Tensor], start: int
    ) -> FloatingBaseState:
        """Select one historical camera pose per vision row using the configured lag."""
        history = aux["sensor_aux_history"]
        joint_history = aux["sensor_joint_history"]
        batch = aux["f"].shape[0]
        rows = torch.arange(start, batch, device=history.device)
        if history.shape[:2] != (batch, SENSOR_HISTORY_LENGTH) or history.shape[-1] != 7:
            raise ValueError("sensor_aux_history must have shape (B, 5, 7)")
        if (
            joint_history.shape[:2] != (batch, SENSOR_HISTORY_LENGTH)
            or joint_history.shape[-1] != NUM_JOINTS
        ):
            raise ValueError("sensor_joint_history must have shape (B, 5, 29)")
        lag = torch.randint(
            SENSOR_LAG[0], SENSOR_LAG[1] + 1, (rows.shape[0],), device=history.device
        )
        index = SENSOR_HISTORY_LENGTH - 1 - lag
        seen_aux = history[rows, index]
        seen_joints = joint_history[rows, index]
        zeros3 = seen_aux.new_zeros(seen_aux.shape[0], 3)
        return (
            seen_aux[:, :3],
            quat_to_mat(seen_aux[:, 3:7]),
            zeros3,
            zeros3,
            seen_joints,
            torch.zeros_like(seen_joints),
        )

    def _reference_goal(self, state: FloatingBaseState, frames: torch.Tensor) -> torch.Tensor:
        """Build the official stride-5 reference window in the current robot root frame."""
        if self.tracking_mdp is None:
            return state[0].new_zeros(*frames.shape, REFERENCE_GOAL_DIM)
        motion = self.tracking_mdp.motion
        clip_end = motion.clip_end[motion.clip_id[frames]]
        offsets = (
            torch.arange(REFERENCE_FRAMES, dtype=frames.dtype, device=frames.device)
            * REFERENCE_STRIDE
        )
        future = torch.minimum(frames.unsqueeze(-1) + offsets, clip_end.unsqueeze(-1))
        ref_position, ref_rotation, _, _, ref_joint_pos, ref_joint_vel = motion.ref_state(
            future.reshape(-1)
        )
        batch_shape = (*frames.shape, REFERENCE_FRAMES)
        ref_position = ref_position.reshape(*batch_shape, 3)
        ref_rotation = ref_rotation.reshape(*batch_shape, 3, 3)
        ref_joint_pos = ref_joint_pos.reshape(*batch_shape, NUM_JOINTS)
        ref_joint_vel = ref_joint_vel.reshape(*batch_shape, NUM_JOINTS)
        position, rotation = state[0], state[1]
        root_rotation_t = rotation.transpose(-1, -2).unsqueeze(-3)
        relative_position = matvec(root_rotation_t, ref_position - position.unsqueeze(-2))
        relative_rotation = mat_to_6d(matmul(root_rotation_t, ref_rotation))
        reference = torch.cat(
            (ref_joint_pos, ref_joint_vel, relative_position, relative_rotation), dim=-1
        )
        return reference.flatten(-2, -1)

    def _probe_features(
        self, state: FloatingBaseState, aux: Mapping[str, torch.Tensor]
    ) -> torch.Tensor | None:
        if self.terrain_probe is None:
            return None
        position, rotation, _, _, joints, _ = state
        state_aux = torch.cat((position, self._rotation_to_quat(rotation)), -1)
        return self.terrain_probe(state_aux, joints, aux["terrain_id"])

    def _critic_features_with_probe(
        self,
        state: FloatingBaseState,
        aux: Mapping[str, torch.Tensor],
        normalized_context: torch.Tensor | None,
        probe: torch.Tensor | None,
    ) -> torch.Tensor:
        parts = [self.codec.features(state), self._reference_goal(state, aux["f"])]
        if normalized_context is not None:
            parts.append(normalized_context)
        if probe is not None:
            parts.append(probe)
        return torch.cat(parts, -1)

    def wm_features(
        self,
        state: FloatingBaseState,
        action: torch.Tensor,
        normalized_context: torch.Tensor | None,
        aux: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        joint_offset = (
            0.0
            if normalized_context is None
            else normalized_context[..., 1 : 1 + NUM_JOINTS] * 0.01
        )
        processed_action = self.default_joint_pos + joint_offset + self.action_scale * action
        state_features = self.codec.features(state)
        probe = self._probe_features(state, aux)
        if self._publish_critic_features:
            critic_parts = [state_features, self._reference_goal(state, aux["f"])]
            if normalized_context is not None:
                critic_parts.append(normalized_context)
            if probe is not None:
                critic_parts.append(probe)
            self._last_critic_features = torch.cat(critic_parts, -1)
        parts = [state_features, processed_action]
        if normalized_context is not None:
            parts.append(normalized_context)
        if probe is not None:
            parts.append(probe)
        return torch.cat(parts, -1)

    @property
    def last_critic_features(self) -> torch.Tensor:
        """Critic input for the state used by the latest WM step."""
        if self._last_critic_features is None:
            raise RuntimeError("wm_features must run before last_critic_features is read")
        return self._last_critic_features

    def critic_features(
        self,
        state: FloatingBaseState,
        aux: Mapping[str, torch.Tensor],
        normalized_context: torch.Tensor | None,
    ) -> torch.Tensor:
        return self._critic_features_with_probe(
            state, aux, normalized_context, self._probe_features(state, aux)
        )

    def normalize_context(self, context: torch.Tensor) -> torch.Tensor:
        """Use exactly the tracking task's 33D simulator-context normalization."""
        if self.tracking_mdp is None:
            return context
        return self.tracking_mdp.normalize_context(context)

    def reward(
        self,
        state: FloatingBaseState,
        aux: Mapping[str, torch.Tensor],
        action: torch.Tensor,
        previous_action: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.tracking_mdp is not None:
            return self.tracking_mdp.reward(state, {"f": aux["f"]}, action, previous_action)
        if previous_action is None:
            previous_action = torch.zeros_like(action)
        position, rotation, _, _, joints, _ = state
        upright = rotation[..., 2, 2].clamp(min=0.0)
        alive = (position[..., 2] > 0.25).to(position.dtype) * upright
        smooth = (action - previous_action).square().mean(-1)
        return alive - 0.01 * smooth - 0.001 * joints.square().mean(-1)

    def _normalized_termination_error(
        self, state: FloatingBaseState, frames: torch.Tensor
    ) -> torch.Tensor:
        position, rotation = state[0], state[1]
        if self.tracking_mdp is None:
            height_error = torch.relu(0.25 - position[..., 2])
            tilt_error = torch.relu(0.2 - rotation[..., 2, 2])
            height_threshold, tilt_threshold = 0.25, 0.8
            reference_position = torch.zeros_like(position)
        else:
            reference_position, reference_rotation = self.tracking_mdp.motion.ref_state(frames)[:2]
            height_error = (reference_position[..., 2] - position[..., 2]).abs()
            tilt_error = (reference_rotation[..., 2, 2] - rotation[..., 2, 2]).abs()
            height_threshold = float(self.tracking_mdp.cfg.term_height)
            tilt_threshold = float(self.tracking_mdp.cfg.term_tilt)
        far_error = (reference_position - position).norm(dim=-1)
        return torch.stack(
            (
                height_error / height_threshold,
                tilt_error / tilt_threshold,
                far_error / ANCHOR_FAR_THRESHOLD,
            ),
            dim=-1,
        ).amax(dim=-1)

    def termination(
        self, state: FloatingBaseState, aux: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        """Return the official height/tilt/1m-anchor hard termination."""
        return self._normalized_termination_error(state, aux["f"]) > 1.0

    def compile_manager_heads(self) -> None:
        """Compile environment-step reward heads once for CUDA learner runs."""
        if self.default_joint_pos.device.type != "cuda" or self._manager_reward_fn is not None:
            return
        self._manager_reward_fn = torch.compile(self.reward)
        self._manager_termination_fn = torch.compile(self.termination)

    def manager_reward(
        self,
        state: FloatingBaseState,
        aux: Mapping[str, torch.Tensor],
        action: torch.Tensor,
        previous_action: torch.Tensor | None,
    ) -> torch.Tensor:
        function = self._manager_reward_fn or self.reward
        return function(state, aux, action, previous_action)

    def manager_termination(
        self, state: FloatingBaseState, aux: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        function = self._manager_termination_fn or self.termination
        return function(state, aux)

    def soft_termination(
        self, state: FloatingBaseState, aux: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        """Apply one sigmoid to the maximum normalized hard-rule error."""
        error = self._normalized_termination_error(state, aux["f"])
        return torch.sigmoid((error - 1.0) / TERMINATION_SOFTNESS)

    def valid_imagination_start(
        self, state: FloatingBaseState, aux: Mapping[str, torch.Tensor], horizon: int
    ) -> torch.Tensor:
        if self.tracking_mdp is not None:
            frames = aux["f"]
            motion = self.tracking_mdp.motion
            clip_end = motion.clip_end[motion.clip_id[frames]]
            return frames + horizon <= clip_end
        return torch.ones(state[0].shape[0], dtype=torch.bool, device=state[0].device)

    def to(self, device: str | torch.device) -> "VisualParkourMdp":
        """Move imagination-only sensor tensors and callback kinematics."""
        device = torch.device(device)
        new = copy.copy(self)
        new.codec = self.codec.to(device)
        new.directions = self.directions.to(device)
        if self.tracking_mdp is not None:
            new.tracking_mdp = self.tracking_mdp.to(device)
        new.default_joint_pos = self.default_joint_pos.to(device)
        new.action_scale = self.action_scale.to(device)
        new._manager_reward_fn = None
        new._manager_termination_fn = None
        new.depth = copy.deepcopy(self.depth)
        if hasattr(new.depth, "to"):
            new.depth = new.depth.to(device)
        if self.ray_renderer is not None and hasattr(self.ray_renderer, "to"):
            new.ray_renderer = self.ray_renderer.to(device)
        if self.terrain_probe is not None:
            new.terrain_probe = copy.deepcopy(self.terrain_probe)
            if hasattr(self.terrain_probe.body_pose, "to"):
                new.terrain_probe.body_pose = self.terrain_probe.body_pose.to(device)
            new.terrain_probe = new.terrain_probe.to(device)
        return new

    def _rotation_to_quat(self, rotation: torch.Tensor) -> torch.Tensor:
        from unisupermimic.contracts.geometry import mat_to_quat

        return mat_to_quat(rotation)


__all__ = ["VisualParkourMdp"]
