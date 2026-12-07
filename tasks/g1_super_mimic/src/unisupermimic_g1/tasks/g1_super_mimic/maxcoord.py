"""Maximal-coordinate world-model codec over the shared floating-base task state."""

from __future__ import annotations

import copy

import torch

from unisupermimic.contracts.codec import (
    FloatingBaseState,
    flatten_state,
    unflatten_state,
)
from unisupermimic.contracts.geometry import mat_to_6d, matmul, matvec, so3_exp, so3_log

from .analytic_ik import AnalyticIK
from .kinematics import G1Kinematics


def _rot6d_to_mat(value: torch.Tensor) -> torch.Tensor:
    columns = value.unflatten(-1, (3, 2))
    first = torch.nn.functional.normalize(columns[..., 0], dim=-1)
    second = columns[..., 1] - (first * columns[..., 1]).sum(-1, keepdim=True) * first
    second = torch.nn.functional.normalize(second, dim=-1)
    return torch.stack((first, second, torch.cross(first, second, dim=-1)), dim=-1)


class MaxCoordCodec:
    """Fourteen-body local poses/twists with analytic-IK reconstruction."""

    DRIFT_NEW_VELOCITY_WEIGHT = 0.625

    def __init__(
        self,
        kin: G1Kinematics,
        mjcf_path: str,
        num_joints: int,
        *,
        dt: float = 0.02,
    ):
        self.kin = kin
        self.ik = AnalyticIK(mjcf_path, kin.device)
        self.num_bodies = len(kin.tracked_idx)
        self.num_joints = num_joints
        self.dt = dt
        self.state_dim = 13 + 2 * num_joints
        self.feature_dim = 15 * self.num_bodies + 4
        self.increment_dim = 6 * self.num_bodies
        self.error_dim = 6 + 15 * (self.num_bodies - 1)
        self.action_dim = num_joints
        floors = [torch.full((3,), value) for value in (0.01, 0.02)]
        floors += [
            torch.full((3 * (self.num_bodies - 1),), 0.05),
            torch.full((6 * (self.num_bodies - 1),), 0.1),
            torch.full((3 * (self.num_bodies - 1),), 1.0),
            torch.full((3 * (self.num_bodies - 1),), 3.14),
        ]
        self.error_floor = torch.cat(floors).to(kin.device)

    def flatten(self, state: FloatingBaseState) -> torch.Tensor:
        return flatten_state(state)

    def unflatten(self, value: torch.Tensor) -> FloatingBaseState:
        return unflatten_state(value)

    def _body_state(
        self, state: FloatingBaseState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.kin.forward(*state)

    def _local(
        self, state: FloatingBaseState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        body_p, body_R, body_v, body_w = self._body_state(state)
        root_p, root_R = state[0], state[1]
        root_Rt = root_R.transpose(-1, -2).unsqueeze(-3)
        local_p = matvec(root_Rt, body_p - root_p.unsqueeze(-2))
        local_R = matmul(root_Rt, body_R)
        local_v = matvec(root_Rt, body_v)
        local_w = matvec(root_Rt, body_w)
        return local_p, local_R, local_v, local_w

    def features(self, state: FloatingBaseState) -> torch.Tensor:
        local_p, local_R, local_v, local_w = self._local(state)
        root_g = -state[1].transpose(-1, -2)[..., 2, :]
        return torch.cat(
            (
                local_p.flatten(-2),
                mat_to_6d(local_R).flatten(-2),
                local_v.flatten(-2),
                local_w.flatten(-2),
                state[0][..., 2:3],
                root_g,
            ),
            dim=-1,
        )

    def targets(self, state: FloatingBaseState, next_state: FloatingBaseState) -> torch.Tensor:
        _, _, local_v, local_w = self._local(state)
        _, _, next_v, next_w = self._local(next_state)
        return torch.cat(((next_v - local_v).flatten(-2), (next_w - local_w).flatten(-2)), -1)

    def increments(self, state: FloatingBaseState, next_state: FloatingBaseState) -> torch.Tensor:
        return self.error(next_state, state)

    def integrate(
        self, state: FloatingBaseState, target: torch.Tensor, action: torch.Tensor
    ) -> FloatingBaseState:
        del action
        bodies = self.num_bodies
        _, local_R, local_v, local_w = self._local(state)
        delta_v = target[..., : 3 * bodies].unflatten(-1, (bodies, 3))
        delta_w = target[..., 3 * bodies :].unflatten(-1, (bodies, 3))
        next_v, next_w = local_v + delta_v, local_w + delta_w
        weight = self.DRIFT_NEW_VELOCITY_WEIGHT
        pose_v, pose_w = local_v + weight * delta_v, local_w + weight * delta_w

        root_p, root_R = state[0], state[1]
        next_root_p = root_p + matvec(root_R, pose_v[..., 0, :]) * self.dt
        root_delta = so3_exp(pose_w[..., 0, :] * self.dt)
        next_root_R = matmul(root_R, root_delta)

        body_delta = so3_exp(pose_w * self.dt)
        integrated_R = matmul(body_delta, local_R)
        frame_delta = so3_exp(-pose_w[..., 0:1, :] * self.dt)
        next_R = matmul(frame_delta, integrated_R)
        next_v = matvec(frame_delta, next_v)
        next_w = matvec(frame_delta, next_w)

        world_R = matmul(next_root_R.unsqueeze(-3), next_R)
        world_w = matvec(next_root_R.unsqueeze(-3), next_w)
        joint_q, joint_qd = self.ik(world_R, world_w)
        return (
            next_root_p,
            next_root_R,
            matvec(next_root_R, next_v[..., 0, :]),
            matvec(next_root_R, next_w[..., 0, :]),
            joint_q,
            joint_qd,
        )

    def error(self, predicted: FloatingBaseState, target: FloatingBaseState) -> torch.Tensor:
        pred_p, pred_R, pred_v, pred_w = self._local(predicted)
        target_p, target_R, target_v, target_w = self._local(target)
        root_rotation = so3_log(matmul(target[1].transpose(-1, -2), predicted[1]))
        return torch.cat(
            (
                predicted[0] - target[0],
                root_rotation,
                (pred_p[..., 1:, :] - target_p[..., 1:, :]).flatten(-2),
                (mat_to_6d(pred_R[..., 1:, :, :]) - mat_to_6d(target_R[..., 1:, :, :])).flatten(-2),
                (pred_v[..., 1:, :] - target_v[..., 1:, :]).flatten(-2),
                (pred_w[..., 1:, :] - target_w[..., 1:, :]).flatten(-2),
            ),
            dim=-1,
        )

    def to(self, device: str | torch.device) -> MaxCoordCodec:
        device = torch.device(device)
        if device == self.error_floor.device:
            return self
        new = copy.copy(self)
        new.kin = self.kin.to(device)
        new.ik = self.ik.to(device)
        new.error_floor = self.error_floor.to(device)
        return new

    def spec(self) -> dict:
        return {
            "type": "g1_max_coord",
            "num_joints": self.num_joints,
            "num_bodies": self.num_bodies,
            "dt": self.dt,
        }


__all__ = ["MaxCoordCodec"]
