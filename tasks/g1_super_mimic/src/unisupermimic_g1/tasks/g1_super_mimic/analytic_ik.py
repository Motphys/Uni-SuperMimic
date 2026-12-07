"""Analytic joint angles and rates from the tracked G1 body rotations."""

from __future__ import annotations

import math

import mujoco
import torch

from unisupermimic.contracts.geometry import quat_to_mat

from .robot import G1_JOINT_NAMES, TRACKED_BODIES

_TWO_PI = 2 * math.pi
_SIN_CLAMP = 1e-6


def _atan2(y: torch.Tensor, x: torch.Tensor, damp: float) -> torch.Tensor:
    xd, yd = x.detach(), y.detach()
    return torch.atan2(yd, xd) + (xd * y - yd * x) / (xd * xd + yd * yd + damp)


def _damped(value: torch.Tensor, surrogate: torch.Tensor) -> torch.Tensor:
    return surrogate + (value - surrogate).detach()


def _reduce(model, body: int, row_of: dict[int, int], col_of: dict[int, int]):
    path = [body]
    while (ancestor := int(model.body_parentid[path[-1]])) not in row_of:
        path.append(ancestor)
    y = torch.eye(3, dtype=torch.float64)
    axes, joints = [], []
    for link in reversed(path):
        y = y @ quat_to_mat(torch.from_numpy(model.body_quat[link]).double())
        if (joint := int(model.body_jntadr[link])) >= 0:
            axes.append(y @ torch.from_numpy(model.jnt_axis[joint]).double())
            joints.append(joint)
    x = torch.stack([axes[0], axes[1], torch.linalg.cross(axes[0], axes[1])])
    count = len(joints)
    qadr = [int(model.jnt_qposadr[joint]) for joint in joints]
    sign, qpos0, lo, hi = torch.zeros(4, 3, dtype=torch.float64)
    sign[:count] = 1.0
    if count == 3:
        sign[2] = round(float(axes[2] @ x[2]))
    qpos0[:count] = torch.from_numpy(model.qpos0[qadr])
    lo[:count], hi[:count] = torch.from_numpy(model.jnt_range[joints]).T
    columns = [col_of[address] for address in qadr] + [-1] * (3 - count)
    return row_of[ancestor], x.T, (x @ y).T, sign, qpos0, lo, hi, columns


class AnalyticIK:
    """Batched analytic IK for the 14 tracked bodies in the G1 MJCF."""

    def __init__(self, mjcf_path: str, device: str | torch.device):
        model = mujoco.MjModel.from_xml_path(mjcf_path)  # pyright: ignore[reportAttributeAccessIssue]
        tracked = [model.body(name).id for name in TRACKED_BODIES]
        row_of = {body: row for row, body in enumerate(tracked)}
        addresses = [model.jnt_qposadr[model.joint(name).id] for name in G1_JOINT_NAMES]
        col_of = {int(address): column for column, address in enumerate(addresses)}
        parent, a, b, sign, qpos0, lo, hi, columns = zip(
            *(_reduce(model, body, row_of, col_of) for body in tracked[1:]), strict=True
        )
        device = torch.device(device)
        self.parent = torch.tensor(parent, device=device)
        self.child = torch.arange(1, len(tracked), device=device)
        self.A, self.B, self.sign, self.qpos0, self.lo, self.hi = (
            torch.stack(value).to(device=device, dtype=torch.float32)
            for value in (a, b, sign, qpos0, lo, hi)
        )
        self.three = self.sign[:, 2] != 0
        slot_col = torch.tensor(columns).flatten()
        self.perm = slot_col.argsort()[slot_col.lt(0).sum() :].to(device)

    def to(self, device: str | torch.device) -> AnalyticIK:
        device = torch.device(device)
        if all(
            value.device == device
            for value in vars(self).values()
            if isinstance(value, torch.Tensor)
        ):
            return self
        new = object.__new__(AnalyticIK)
        for name, value in vars(self).items():
            setattr(new, name, value.to(device) if isinstance(value, torch.Tensor) else value)
        return new

    def __call__(
        self, rotations: torch.Tensor, angular_velocities: torch.Tensor, damp: float = 1e-2
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = (rotations[..., self.parent, :, :] @ self.A).transpose(-1, -2)
        e = p @ (rotations[..., self.child, :, :] @ self.B)
        delta_w = angular_velocities[..., self.child, :] - angular_velocities[..., self.parent, :]
        w = (p @ delta_w.unsqueeze(-1)).squeeze(-1)

        u1_xy = _atan2(e[..., 2, 1], e[..., 1, 1], damp)
        u2_xy = _atan2(e[..., 0, 2], e[..., 0, 0], damp)
        u1 = _atan2(-e[..., 1, 2], e[..., 2, 2], damp)
        u2 = torch.asin(e[..., 0, 2].clamp(-1 + _SIN_CLAMP, 1 - _SIN_CLAMP))
        u3 = _atan2(-e[..., 0, 1], e[..., 0, 0], damp)
        u = torch.where(
            self.three[:, None],
            torch.stack([u1, u2, u3], dim=-1),
            torch.stack([u1_xy, u2_xy, torch.zeros_like(u3)], dim=-1),
        )
        twin = torch.stack([u1 + math.pi, math.pi - u2, u3 + math.pi], dim=-1)
        q, q_twin = self._qpos(u), self._qpos(twin)
        use_twin = (self.three & (self._cost(q_twin) < self._cost(q)))[..., None]
        u, q = torch.where(use_twin, twin, u), torch.where(use_twin, q_twin, q)

        numerator = e[..., 1, 2] * w[..., 1] + e[..., 2, 2] * w[..., 2]
        cos2 = e[..., 1, 2] ** 2 + e[..., 2, 2] ** 2
        u3d = _damped(numerator / cos2.clamp(min=damp), numerator / (cos2 + damp))
        u3d = torch.where(self.three, u3d, 0.0)
        u2d = torch.cos(u[..., 0]) * w[..., 1] + torch.sin(u[..., 0]) * w[..., 2]
        u1d = w[..., 0] - e[..., 0, 2] * u3d
        velocity = self.sign * torch.stack([u1d, u2d, u3d], dim=-1)
        return q.flatten(-2)[..., self.perm], velocity.flatten(-2)[..., self.perm]

    def _qpos(self, u: torch.Tensor) -> torch.Tensor:
        q = self.sign * u + self.qpos0
        return q - _TWO_PI * torch.round((q - (self.lo + self.hi) / 2) / _TWO_PI)

    def _cost(self, q: torch.Tensor) -> torch.Tensor:
        violation = (self.lo - q).clamp(min=0) + (q - self.hi).clamp(min=0)
        return (violation + 1e-3 * (q - self.qpos0).abs()).sum(-1)


__all__ = ["AnalyticIK"]
