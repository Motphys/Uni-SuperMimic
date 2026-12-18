"""SuperVisualMimic generalized-coordinate world-model state semantics."""

from __future__ import annotations

import math

import torch

from unisupermimic.contracts.codec import FloatingBaseCodec, FloatingBaseState
from unisupermimic.contracts.geometry import matmul, matvec, so3_exp


class GenCoordCodec(FloatingBaseCodec):
    """The 68D representation and 35D velocity-delta output for the 29-joint G1.

    Storage remains ``FloatingBaseCodec``'s ``71D`` full state. Features are
    ``[z(1), gravity_b(3), v_b(3), w_b(3), joint_pos(J), joint_vel(J)]`` and
    outputs are ``[delta_v_b(3), delta_w_b(3), delta_joint_vel(J)]``. Poses
    are integrated semi-implicitly; only the velocity state advances by the
    full predicted delta.
    """

    running_output_norm = False
    drop_last_window_action = True
    wm_loss_divisor = 1

    def __init__(self, num_joints: int = 29, *, dt: float = 0.02, decimation: int = 4):
        """Configure the control period and number of semi-implicit simulator substeps."""
        if isinstance(decimation, bool) or not isinstance(decimation, int) or decimation <= 0:
            raise ValueError(f"GenCoordCodec decimation must be a positive int, got {decimation!r}")
        super().__init__(num_joints, dt=dt)
        self.decimation = decimation
        self.substep_coeff = (decimation + 1) / (2 * decimation)
        self.feature_dim = 10 + 2 * num_joints
        self.increment_dim = 6 + num_joints
        self.error_floor = torch.cat(
            (
                torch.full((3,), 2e-2),
                torch.full((3,), 5e-2),
                torch.full((num_joints,), 5e-2),
            )
        )

    def features(self, state: FloatingBaseState) -> torch.Tensor:
        """Return ``[z, g_b, v_b, w_b, q, qdot]`` in the current root frame."""
        position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
        rotation_t = rotation.transpose(-1, -2)
        gravity = torch.zeros_like(lin_vel)
        gravity[..., 2] = -1.0
        return torch.cat(
            (
                position[..., 2:3],
                matvec(rotation_t, gravity),
                matvec(rotation_t, lin_vel),
                matvec(rotation_t, ang_vel),
                joint_pos,
                joint_vel,
            ),
            -1,
        )

    @staticmethod
    def increments(state: FloatingBaseState, next_state: FloatingBaseState) -> torch.Tensor:
        """Return root-frame linear/angular velocity deltas and joint velocity deltas."""
        _, rotation, lin_vel, ang_vel, _, joint_vel = state
        rotation_t = rotation.transpose(-1, -2)
        return torch.cat(
            (
                matvec(rotation_t, next_state[2] - lin_vel),
                matvec(rotation_t, next_state[3] - ang_vel),
                next_state[5] - joint_vel,
            ),
            -1,
        )

    def targets(self, state: FloatingBaseState, next_state: FloatingBaseState) -> torch.Tensor:
        """Return the unnormalized velocity-delta regression layout."""
        return self.increments(state, next_state)

    def integrate(
        self, state: FloatingBaseState, target: torch.Tensor, action: torch.Tensor
    ) -> FloatingBaseState:
        """Apply SuperVisualMimic's semi-implicit generalized-coordinate integration."""
        del action
        position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
        delta_v, delta_w, delta_joint_vel = target.split((3, 3, self.num_joints), -1)
        rotation_t = rotation.transpose(-1, -2)
        v_b = matvec(rotation_t, lin_vel)
        w_b = matvec(rotation_t, ang_vel)
        next_v_cur = v_b + delta_v
        next_w_cur = w_b + delta_w
        pose_v = v_b + self.substep_coeff * delta_v
        pose_w = w_b + self.substep_coeff * delta_w
        next_position = position + matvec(rotation, pose_v) * self.dt
        next_rotation = matmul(so3_exp(matvec(rotation, pose_w) * self.dt), rotation)
        return (
            next_position,
            next_rotation,
            matvec(rotation, next_v_cur),
            matvec(rotation, next_w_cur),
            joint_pos + (joint_vel + self.substep_coeff * delta_joint_vel) * self.dt,
            joint_vel + delta_joint_vel,
        )

    @staticmethod
    def error(predicted: FloatingBaseState, target: FloatingBaseState) -> torch.Tensor:
        """Return velocity errors in the target root frame."""
        rotation_t = target[1].transpose(-1, -2)
        return torch.cat(
            (
                matvec(rotation_t, predicted[2] - target[2]),
                matvec(rotation_t, predicted[3] - target[3]),
                predicted[5] - target[5],
            ),
            -1,
        )

    @staticmethod
    def denormalize(
        prediction: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
    ) -> torch.Tensor:
        """Use raw network outputs, without an output running normalization."""
        del mean, std
        return prediction

    def window_error(
        self, predicted: FloatingBaseState, target: FloatingBaseState, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return fixed Bryson-scaled group MSE and the last transition's per-row error."""
        groups = (
            ((predicted[0] - target[0]).square(), 3, 0.01),
            (
                (math.sqrt(0.5) * (predicted[1] - target[1]).flatten(-2)).square(),
                9,
                0.02,
            ),
            ((predicted[4] - target[4]).square(), self.num_joints, 0.1),
            ((predicted[5] - target[5]).square(), self.num_joints, 3.14),
        )
        valid = mask.unsqueeze(-1)
        count = mask.sum().clamp(min=1.0)
        loss = torch.zeros((), device=mask.device, dtype=predicted[0].dtype)
        row_error = torch.zeros_like(mask, dtype=predicted[0].dtype)
        for squared, width, nominal in groups:
            mse = (squared * valid).sum() / (count * width)
            loss = loss + width * mse / nominal**2 / 70
            row_error = row_error + width * squared.mean(-1) / nominal**2 / 70
        return loss, row_error[:, -1]

    def spec(self) -> dict[str, object]:
        """Describe the reference codec for checkpoint compatibility checks."""
        return {
            "type": "gencoord",
            "num_joints": self.num_joints,
            "dt": self.dt,
            "decimation": self.decimation,
        }


__all__ = ["GenCoordCodec"]
