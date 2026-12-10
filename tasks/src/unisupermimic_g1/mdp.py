"""Differentiable heads of the G1 SuperMimic task: observations, goals, rewards, terminations.

The task state is the floating-base state of :class:`unisupermimic.contracts.codec.FloatingBaseCodec`
with the 29 G1 joints; the auxiliary tensor ``f`` is the reference motion frame.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Literal, overload

import torch

from unisupermimic.contracts import MdpBase, TensorSpec
from unisupermimic.contracts.codec import FloatingBaseCodec, FloatingBaseState, invariant_features
from unisupermimic.contracts.geometry import mat_to_6d, matmul, matvec, rot_angle_sq, yaw_mat

from .kinematics import G1Kinematics
from .motion import CONTROL_DT, MotionLib
from .robot import NUM_JOINTS

NUM_J = NUM_JOINTS
STATE_DIM = 13 + 2 * NUM_J
# Upstream-aligned sensor proprio: [gravity_b(3), base_ang_vel(3),
# joint_pos_rel(N), joint_vel(N), last_action(N)].
OBS_DIM = 3 + 3 + NUM_J + NUM_J + NUM_J
TRACKING_OBS_DIM = 3 * NUM_J + 12
# Local goal encoding (kept): dense stride-1 window of heading-frame features —
# root position delta, rot6d, local velocities, and joint targets per frame.
# The same per-frame width feeds the critic's goal block.
GOAL_FRAME_DIM = 73
WM_GOAL_FRAME_DIM = 73
XI_DIM = 33
INV_DIM = 1 + 6 + 3 + 3 + NUM_J + NUM_J
HISTORY_LENGTH = 10

# Noise half-widths match upstream's proprio spec: gravity 0.05, ang_vel 0.2,
# joint_pos 0.01, joint_vel 0.5, actions 0.
OBS_NOISE = torch.cat(
    (
        torch.full((3,), 0.05),
        torch.full((3,), 0.2),
        torch.full((NUM_J,), 0.01),
        torch.full((NUM_J,), 0.5),
        torch.zeros(NUM_J),
    )
)
TRACKING_OBS_NOISE = torch.cat(
    (
        torch.full((NUM_J,), 0.01),
        torch.full((NUM_J,), 0.5),
        torch.full((3,), 0.2),
        torch.full((3,), 0.05),
        torch.zeros(NUM_J),
        torch.full((6,), 0.05),
    )
)
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_amp: float = 0.0
    amp_tol: float = 0.02
    amp_scale: float = 0.5
    amp_min_height: float = 0.8
    amp_ankles: tuple[int, int] = (3, 6)
    w_speed: float = 0.0
    speed_min: float = 2.0
    speed_tol: float = 0.3
    speed_scale: float = 1.5
    speed_bodies: tuple[int, int, int, int] = (3, 6, 9, 11)
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8


def compile_step_path_function(function, backend: str | None):
    """``torch.compile`` with the given inductor backend, or inductor's default for ``None``."""
    if backend is None:
        return torch.compile(function)
    return torch.compile(function, backend=backend)


def step_path_compile_backend(device: torch.device) -> str | None:
    """torch.compile backend for the step-path functions running on ``device``.

    Same policy as the learner: torch.compile's default everywhere except MPS,
    which keeps AOTAutograd without kernel generation because Inductor's Metal
    codegen is not usable there.
    """
    return "aot_eager" if device.type == "mps" else None


class MDP(MdpBase):
    """The G1 task heads over the floating-base codec (``f`` is the motion frame index)."""

    uses_previous_action = True
    context_dim = XI_DIM
    obs_dim = OBS_DIM
    goal_frame_dim = GOAL_FRAME_DIM
    max_step_reward = MAX_STEP_REWARD
    # Hot per-step functions that ``compile_step_path`` wraps. Listed here so a
    # device copy (``to``) can rebuild the wrappers bound to the copy.
    STEP_PATH_FUNCTIONS = (
        "observe",
        "goal",
        "reward",
        "termination",
        "add_noise",
        "normalize_context",
    )

    def __init__(
        self,
        kin: G1Kinematics,
        motion: MotionLib,
        default_q: torch.Tensor,
        codec: FloatingBaseCodec,
        cfg: RewardCfg | None = None,
        goal_frames: int = 10,
        history_length: int = HISTORY_LENGTH,
        critic_feature_mode: str = "goal",
        observation_mode: str = "proprio",
    ):
        if default_q.shape != (NUM_J,):
            raise ValueError(
                f"SuperMimic default_q must have shape {(NUM_J,)}, got {default_q.shape}"
            )
        if codec.num_joints != NUM_J:
            raise ValueError(f"SuperMimic requires a {NUM_J}-joint floating-base codec")
        if critic_feature_mode not in ("goal", "tracking"):
            raise ValueError("critic_feature_mode must be 'goal' or 'tracking'")
        if observation_mode not in ("proprio", "tracking"):
            raise ValueError("observation_mode must be 'proprio' or 'tracking'")
        self.kin = kin
        self.motion = motion
        self.codec = codec
        self.cfg = RewardCfg() if cfg is None else cfg
        self.critic_feature_mode = critic_feature_mode
        self.observation_mode = observation_mode
        self.obs_dim = TRACKING_OBS_DIM if observation_mode == "tracking" else OBS_DIM
        if isinstance(goal_frames, bool) or goal_frames <= 0:
            raise ValueError(f"goal_frames must be positive, got {goal_frames}")
        if isinstance(history_length, bool) or history_length <= 0:
            raise ValueError(f"history_length must be positive, got {history_length}")
        self.goal_frames = goal_frames
        self.goal_dim = GOAL_FRAME_DIM * goal_frames
        self.history_length = history_length
        self.default_q = default_q
        middle = (kin.q_lo + kin.q_hi) / 2
        half_range = (kin.q_hi - kin.q_lo) / 2
        self.soft_lo = middle - half_range * self.cfg.soft_limit_factor
        self.soft_hi = middle + half_range * self.cfg.soft_limit_factor
        device = default_q.device
        noise = TRACKING_OBS_NOISE if observation_mode == "tracking" else OBS_NOISE
        self.obs_noise = noise.to(device)
        self._compile_backend: str | None = None

    def compile_step_path(self, backend: str | None = None) -> None:
        """torch.compile the hot per-step functions on this instance.

        ``backend=None`` selects per device (``step_path_compile_backend``). The
        wrappers are stored per instance, so an MDP that is never compiled keeps
        the plain functions.
        """
        self._compile_backend = backend
        type(self)._wrap_step_path(self, backend)

    @classmethod
    def _wrap_step_path(cls, instance: "MDP", backend: str | None) -> None:
        if backend is None:
            backend = step_path_compile_backend(instance.default_q.device)
        for name in cls.STEP_PATH_FUNCTIONS:
            function = getattr(cls, name).__get__(instance)
            setattr(instance, name, compile_step_path_function(function, backend))

    def to(self, device: str | torch.device) -> MDP:
        """Return a copy on ``device``; the original instance is left untouched."""
        device = torch.device(device)
        if device == self.default_q.device:
            return self
        return self._copy_on(device)

    def _copy_on(self, device: torch.device) -> MDP:
        new = copy.copy(self)
        new.kin = self.kin.to(device)
        new.motion = self.motion.to(device)
        new.codec = self.codec.to(device)
        for name in ("default_q", "soft_lo", "soft_hi", "obs_noise"):
            setattr(new, name, getattr(self, name).to(device))
        # Compiled step-path wrappers close over the instance they were built
        # from. A shallow copy would pair its own (moved) inputs with the
        # original's tensors, which breaks under torch.compile as soon as the
        # two live on different devices (the MPS learner copy of a CPU env MDP).
        if any(name in vars(self) for name in self.STEP_PATH_FUNCTIONS):
            type(self)._wrap_step_path(new, self._compile_backend)
        return new

    @staticmethod
    def aux(frames: torch.Tensor) -> dict[str, torch.Tensor]:
        """The auxiliary record of one step: the reference motion frame."""
        return {"f": frames}

    @property
    def aux_schema(self) -> dict[str, TensorSpec]:
        return {"f": TensorSpec((), torch.int64)}

    def advance_aux(self, aux: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {"f": aux["f"] + 1}

    def observe(
        self,
        state: FloatingBaseState,
        previous_action: torch.Tensor | None,
        context: torch.Tensor,
        aux: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Return the configured noise-free proprio or reference-tracking observation."""
        assert previous_action is not None
        _, rotation, _, angular_velocity, joint_pos, joint_vel = state
        rotation_t = rotation.transpose(-1, -2)
        gravity = -rotation[..., 2, :]
        if self.observation_mode == "tracking":
            relative_rotation = mat_to_6d(matmul(rotation_t, self.motion.ref_state(aux["f"])[1]))
            return torch.cat(
                (
                    joint_pos - self.default_q - context[..., 1:30],
                    joint_vel,
                    matvec(rotation_t, angular_velocity),
                    gravity,
                    previous_action,
                    relative_rotation,
                ),
                -1,
            )
        return torch.cat(
            (
                gravity,
                matvec(rotation_t, angular_velocity),
                joint_pos - self.default_q,
                joint_vel,
                previous_action,
            ),
            -1,
        )

    def add_noise(self, obs: torch.Tensor) -> torch.Tensor:
        return obs + (2 * torch.rand_like(obs) - 1) * self.obs_noise

    def goal(self, state: FloatingBaseState, aux: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return the local goal window (state-independent, heading-frame)."""
        del state
        return self.motion.goal(aux["f"], self.goal_frames)

    @overload
    def reward(
        self,
        state: FloatingBaseState,
        aux: dict[str, torch.Tensor],
        action: torch.Tensor,
        previous_action: torch.Tensor | None,
        terms: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def reward(
        self,
        state: FloatingBaseState,
        aux: dict[str, torch.Tensor],
        action: torch.Tensor,
        previous_action: torch.Tensor | None,
        terms: Literal[True],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]: ...

    def reward(
        self,
        state: FloatingBaseState,
        aux: dict[str, torch.Tensor],
        action: torch.Tensor,
        previous_action: torch.Tensor | None,
        terms: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compare a state with its reference and return the dt-weighted reward."""
        assert previous_action is not None
        frames = aux["f"]
        cfg, motion = self.cfg, self.motion
        position, rotation, linear_velocity, angular_velocity, joint_pos, joint_vel = state
        body_p, body_R, body_v, body_w = self.kin.forward(
            position,
            rotation,
            linear_velocity,
            angular_velocity,
            joint_pos,
            joint_vel,
        )
        ref_p, ref_R = motion.ref_state(frames)[:2]
        reference_body_p, reference_body_R, reference_body_v, reference_body_w = motion.body_state(
            frames
        )
        delta_rotation = yaw_mat(matmul(rotation, ref_R.transpose(-1, -2)))
        anchor = torch.cat((position[..., :2], ref_p[..., 2:3]), -1)
        ref_body_p = anchor.unsqueeze(-2) + matvec(
            delta_rotation.unsqueeze(-3), reference_body_p - ref_p.unsqueeze(-2)
        )
        ref_body_R = matmul(delta_rotation.unsqueeze(-3), reference_body_R)
        error_pos = ((ref_body_p - body_p) ** 2).sum(-1).mean(-1)
        error_ori = rot_angle_sq(ref_body_R, body_R).mean(-1)
        error_linvel = ((reference_body_v - body_v) ** 2).sum(-1).mean(-1)
        error_angvel = ((reference_body_w - body_w) ** 2).sum(-1).mean(-1)
        error_root_pos = ((ref_p - position) ** 2).sum(-1)
        error_root_ori = rot_angle_sq(ref_R, rotation)
        tracking = (
            torch.exp(-error_pos / cfg.body_pos_std**2)
            + torch.exp(-error_ori / cfg.body_ori_std**2)
            + torch.exp(-error_linvel / cfg.body_linvel_std**2)
            + torch.exp(-error_angvel / cfg.body_angvel_std**2)
            + 0.5 * torch.exp(-error_root_pos / cfg.root_pos_std**2)
            + 0.5 * torch.exp(-error_root_ori / cfg.root_ori_std**2)
        )
        if cfg.w_amp > 0.0:
            ankle_ids = list(cfg.amp_ankles)
            z_pol = body_p[..., ankle_ids, 2].max(dim=-1).values
            z_ref = reference_body_p[..., ankle_ids, 2].max(dim=-1).values
            amp_error = (z_pol - z_ref).abs().sub(cfg.amp_tol).clamp(min=0.0)
            amp = (1.0 - amp_error / cfg.amp_scale).clamp(0.0, 1.0)
            active = (z_ref > cfg.amp_min_height).float()
            tracking = tracking + cfg.w_amp * amp * active
        if cfg.w_speed > 0.0:
            speed_ids = list(cfg.speed_bodies)
            v_pol = body_v[..., speed_ids, :].norm(dim=-1)
            v_ref = reference_body_v[..., speed_ids, :].norm(dim=-1)
            speed_error = (v_pol - v_ref).abs().sub(cfg.speed_tol).clamp(min=0.0)
            speed = (1.0 - speed_error / cfg.speed_scale).clamp(0.0, 1.0)
            active = (v_ref > cfg.speed_min).float()
            tracking = tracking + cfg.w_speed * (speed * active).sum(-1) / active.sum(-1).clamp(
                min=1.0
            )
        action_rate = ((action - previous_action) ** 2).sum(-1)
        joint_limit = (
            torch.relu(joint_pos - self.soft_hi) + torch.relu(self.soft_lo - joint_pos)
        ).sum(-1)
        reward = (
            tracking + cfg.w_action_rate * action_rate + cfg.w_joint_limit * joint_limit
        ) * CONTROL_DT
        if terms:
            return reward, {
                "track": tracking * CONTROL_DT,
                "e_body_pos": error_pos,
                "e_body_ori": error_ori,
                "e_root_pos": error_root_pos,
                "action_rate": action_rate,
                "joint_limit": joint_limit,
            }
        return reward

    def termination(self, state: FloatingBaseState, aux: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return hard termination from root height and tilt deviations."""
        frames = aux["f"]
        position, rotation = state[0], state[1]
        ref_p, ref_R = self.motion.ref_state(frames)[:2]
        error_height = (ref_p[..., 2] - position[..., 2]).abs()
        error_tilt = (ref_R[..., 2, 2] - rotation[..., 2, 2]).abs()
        return (error_height > self.cfg.term_height) | (error_tilt > self.cfg.term_tilt)

    def soft_termination(
        self,
        state: FloatingBaseState,
        aux: dict[str, torch.Tensor],
        height_temperature: float = 0.02,
        tilt_temperature: float = 0.04,
    ) -> torch.Tensor:
        """Return the differentiable imagined-rollout termination probability."""
        frames = aux["f"]
        position, rotation = state[0], state[1]
        ref_p, ref_R = self.motion.ref_state(frames)[:2]
        error_height = (ref_p[..., 2] - position[..., 2]).abs()
        error_tilt = (ref_R[..., 2, 2] - rotation[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((error_height - self.cfg.term_height) / height_temperature)) * (
            1 - torch.sigmoid((error_tilt - self.cfg.term_tilt) / tilt_temperature)
        )
        return 1 - alive

    def critic_features(
        self,
        state: FloatingBaseState,
        aux: dict[str, torch.Tensor],
        normalized_context: torch.Tensor,
    ) -> torch.Tensor:
        """Return the configured privileged state, tracking and reference features."""
        frames = aux["f"]
        goal = self.motion.goal(frames, self.goal_frames)
        if self.critic_feature_mode == "goal":
            return torch.cat((invariant_features(state), goal, normalized_context), -1)

        position, rotation, linear_velocity, angular_velocity, joint_pos, joint_vel = state
        heading_t = yaw_mat(rotation).transpose(-1, -2)
        ref_p, ref_R, _, _, ref_q, _ = self.motion.ref_state(frames)
        body_p = self.kin.forward(
            position,
            rotation,
            linear_velocity,
            angular_velocity,
            joint_pos,
            joint_vel,
        )[0]
        delta_rotation = yaw_mat(matmul(rotation, ref_R.transpose(-1, -2)))
        anchor = torch.cat((position[..., :2], ref_p[..., 2:3]), -1)
        reference_body_p = self.motion.body_state(frames)[0]
        ref_body_p = anchor.unsqueeze(-2) + matvec(
            delta_rotation.unsqueeze(-3), reference_body_p - ref_p.unsqueeze(-2)
        )
        body_error = matvec(heading_t.unsqueeze(-3), ref_body_p - body_p).flatten(-2)
        root_error = matvec(heading_t, ref_p - position)
        relative_rotation = mat_to_6d(matmul(rotation.transpose(-1, -2), ref_R))
        return torch.cat(
            (
                invariant_features(state),
                ref_q - joint_pos,
                body_error,
                root_error,
                relative_rotation,
                normalized_context,
                goal,
            ),
            -1,
        )

    def normalize_context(self, context: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (
                (context[..., :1] - 0.75) / 0.45,
                context[..., 1:30] / 0.01,
                context[..., 30:33] / 0.05,
            ),
            -1,
        )

    def valid_imagination_start(
        self, state: FloatingBaseState, aux: dict[str, torch.Tensor], horizon: int
    ) -> torch.Tensor:
        del state
        frames = aux["f"]
        clip_end = self.motion.clip_end[self.motion.clip_id[frames]]
        return frames + horizon <= clip_end

    def ref_state(self, aux: dict[str, torch.Tensor]) -> FloatingBaseState:
        return self.motion.ref_state(aux["f"])

    def clip_info(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return owning clip, its inclusive bounds, and the frame's one-second bin."""
        clips = self.motion.clip_id[frames]
        return {
            "clip_id": clips,
            "clip_start": self.motion.clip_start[clips],
            "clip_end": self.motion.clip_end[clips],
            "frame_bin": self.motion.frame_bin[frames],
        }
