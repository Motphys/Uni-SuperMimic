"""Original GenCoord state representation adapted to the Uni-SuperMimic codec."""

from __future__ import annotations

import copy
from typing import Any

import torch

from unisupermimic.contracts.codec import FloatingBaseState, StateCodec
from unisupermimic.contracts.geometry import matvec, quat_to_mat, so3_exp


def _quat_apply(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    return matvec(quat_to_mat(quat), vector)


class GenCoordCodec:
    """G1 floating-base codec with the reference 35D velocity-delta target.

    State storage follows the Uni-SuperMimic ``FloatingBaseState`` tuple and its
    standard flatten layout. The world model feature layout is the original
    ``[z, gravity_b, v_b, w_b, q, qd]`` representation.
    """

    def __init__(
        self,
        num_joints: int,
        default_joint_pos: torch.Tensor,
        dt: float = 0.02,
        decimation: int = 4,
    ):
        if default_joint_pos.shape != (num_joints,):
            raise ValueError("default_joint_pos must have shape (num_joints,)")
        if dt <= 0.0 or decimation <= 0:
            raise ValueError("dt and decimation must be positive")
        self.num_joints = num_joints
        self.default_joint_pos = default_joint_pos
        self.dt = dt
        self.decimation = decimation
        self.substep_coeff = (decimation + 1.0) / (2.0 * decimation)
        self.state_dim = 13 + 2 * num_joints
        self.feature_dim = 10 + 2 * num_joints
        self.increment_dim = 6 + num_joints
        # The network still predicts only velocity deltas, but supervision is
        # applied after integration to root pose and joint state.
        self.error_dim = 12 + 2 * num_joints
        self.action_dim = num_joints
        self.error_floor = torch.cat(
            (
                torch.full((3,), 1.0e-2, device=default_joint_pos.device),
                torch.full((9,), 2.0e-2, device=default_joint_pos.device),
                torch.full((num_joints,), 1.0e-1, device=default_joint_pos.device),
                torch.full((num_joints,), 3.14, device=default_joint_pos.device),
            )
        )

    def flatten(self, state: FloatingBaseState) -> torch.Tensor:
        position, rotation, linear_velocity, angular_velocity, joint_pos, joint_vel = state
        from unisupermimic.contracts.codec import flatten_state

        return flatten_state(
            (position, rotation, linear_velocity, angular_velocity, joint_pos, joint_vel)
        )

    def unflatten(self, value: torch.Tensor) -> FloatingBaseState:
        from unisupermimic.contracts.codec import unflatten_state

        return unflatten_state(value)

    def features(self, state: FloatingBaseState) -> torch.Tensor:
        position, rotation, linear_velocity, angular_velocity, joint_pos, joint_vel = state
        root_quat = self._rotation_to_quat(rotation)
        world_down = torch.zeros_like(linear_velocity)
        world_down[..., 2] = -1.0
        return torch.cat(
            (
                position[..., 2:3],
                _quat_apply_inverse(root_quat, world_down),
                _quat_apply_inverse(root_quat, linear_velocity),
                _quat_apply_inverse(root_quat, angular_velocity),
                joint_pos,
                joint_vel,
            ),
            dim=-1,
        )

    def increments(self, state: FloatingBaseState, next_state: FloatingBaseState) -> torch.Tensor:
        _, rotation, linear_velocity, angular_velocity, _, joint_vel = state
        _, _, next_linear_velocity, next_angular_velocity, _, next_joint_vel = next_state
        root_quat = self._rotation_to_quat(rotation)
        return torch.cat(
            (
                _quat_apply_inverse(root_quat, next_linear_velocity)
                - _quat_apply_inverse(root_quat, linear_velocity),
                _quat_apply_inverse(root_quat, next_angular_velocity)
                - _quat_apply_inverse(root_quat, angular_velocity),
                next_joint_vel - joint_vel,
            ),
            dim=-1,
        )

    def targets(self, state: FloatingBaseState, next_state: FloatingBaseState) -> torch.Tensor:
        return self.increments(state, next_state)

    def integrate(
        self, state: FloatingBaseState, target: torch.Tensor, action: torch.Tensor
    ) -> FloatingBaseState:
        del action
        position, rotation, linear_velocity, angular_velocity, joint_pos, joint_vel = state
        root_quat = self._rotation_to_quat(rotation)
        dv, dw, dq = target.split((3, 3, self.num_joints), dim=-1)
        next_v_body = _quat_apply_inverse(root_quat, linear_velocity) + dv
        next_w_body = _quat_apply_inverse(root_quat, angular_velocity) + dw
        next_joint_vel = joint_vel + dq
        next_joint_pos = joint_pos + (joint_vel + self.substep_coeff * dq) * self.dt
        next_v_world = _quat_apply(root_quat, next_v_body)
        next_w_world = _quat_apply(root_quat, next_w_body)
        pose_v_world = _quat_apply(
            root_quat, _quat_apply_inverse(root_quat, linear_velocity) + self.substep_coeff * dv
        )
        pose_w_body = _quat_apply_inverse(root_quat, angular_velocity) + self.substep_coeff * dw
        next_position = position + pose_v_world * self.dt
        next_rotation = rotation @ so3_exp(pose_w_body * self.dt)
        return (
            next_position,
            next_rotation,
            next_v_world,
            next_w_world,
            next_joint_pos,
            next_joint_vel,
        )

    def error(self, predicted: FloatingBaseState, target: FloatingBaseState) -> torch.Tensor:
        """Return the official post-integration GenCoord supervision channels.

        Root rotation uses ``sqrt(1/2) * R`` so its squared Euclidean error is
        the small-angle squared rotation error. Root twist and derived
        height/gravity channels are deliberately not scored independently.
        """
        predicted_position, predicted_rotation, _, _, predicted_joint_pos, predicted_joint_vel = (
            predicted
        )
        target_position, target_rotation, _, _, target_joint_pos, target_joint_vel = target
        return torch.cat(
            (
                predicted_position - target_position,
                (predicted_rotation - target_rotation).flatten(-2, -1) * (0.5**0.5),
                predicted_joint_pos - target_joint_pos,
                predicted_joint_vel - target_joint_vel,
            ),
            dim=-1,
        )

    def error_statistics(
        self, state: FloatingBaseState, next_state: FloatingBaseState
    ) -> torch.Tensor:
        """Return samples used by the generic learner's error normalizer."""
        return self.error(next_state, state)

    def error_scale(self, empirical_std: torch.Tensor) -> torch.Tensor:
        """Use fixed Bryson nominal errors instead of empirical delta scales."""
        del empirical_std
        return self.error_floor

    def to(self, device: str | torch.device) -> "GenCoordCodec":
        device = torch.device(device)
        if device == self.default_joint_pos.device and device == self.error_floor.device:
            return self
        copied = copy.copy(self)
        copied.default_joint_pos = self.default_joint_pos.to(device)
        copied.error_floor = self.error_floor.to(device)
        return copied

    def spec(self) -> dict[str, Any]:
        return {
            "type": "visual_gencoord",
            "num_joints": self.num_joints,
            "dt": self.dt,
            "decimation": self.decimation,
        }

    @staticmethod
    def _rotation_to_quat(rotation: torch.Tensor) -> torch.Tensor:
        from unisupermimic.contracts.geometry import mat_to_quat

        return mat_to_quat(rotation)


def _quat_apply_inverse(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    return matvec(quat_to_mat(quat).transpose(-1, -2), vector)


__all__ = ["GenCoordCodec"]
