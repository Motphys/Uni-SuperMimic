"""TerrainProbe features for differentiable imagined states."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn

from unisupermimic.contracts.geometry import matvec, quat_to_mat

from .boxes import box_clearance, nearest_box, signed_distance

BodyPoseFn = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


class TerrainProbe(nn.Module):
    """Clearance and root-frame normal for fixed robot collision probe points."""

    def __init__(
        self,
        body_pose: BodyPoseFn,
        terrain_table: torch.Tensor,
        point_body_indices: torch.Tensor,
        point_local: torch.Tensor,
        point_radius: torch.Tensor,
        reach: float = 0.25,
    ) -> None:
        super().__init__()
        if point_body_indices.ndim != 1 or point_local.shape != (point_body_indices.numel(), 3):
            raise ValueError("probe point indices/local coordinates have incompatible shapes")
        if point_radius.shape != (point_body_indices.numel(),):
            raise ValueError("probe radii must have one value per point")
        if reach <= 0.0:
            raise ValueError("reach must be positive")
        self.body_pose = body_pose
        self.reach = reach
        self.num_points = int(point_body_indices.numel())
        self.dim = 4 * self.num_points
        self._point_body_indices_tuple = tuple(
            int(index) for index in point_body_indices.detach().cpu().tolist()
        )
        self.register_buffer(
            "point_body_indices", point_body_indices.to(torch.long), persistent=False
        )
        self.register_buffer("point_local", point_local.to(torch.float32), persistent=False)
        self.register_buffer("point_radius", point_radius.to(torch.float32), persistent=False)
        self.register_buffer("terrain_table", terrain_table.to(torch.float32), persistent=False)

    def points(self, aux_state: torch.Tensor, joint_pos: torch.Tensor) -> torch.Tensor:
        """Return probe points in world coordinates."""
        selected = getattr(self.body_pose, "selected", None)
        if selected is None:
            body_pos, body_quat = self.body_pose(aux_state, joint_pos)
            pos = body_pos[:, self.point_body_indices]
            quat = body_quat[:, self.point_body_indices]
        else:
            pos, quat = selected(aux_state, joint_pos, self._point_body_indices_tuple)
        return pos + matvec(quat_to_mat(quat), self.point_local.expand_as(pos))

    @torch.no_grad()
    def touching(
        self,
        aux_state: torch.Tensor,
        joint_pos: torch.Tensor,
        terrain_ids: torch.Tensor,
        margin: float = 0.01,
    ) -> torch.Tensor:
        """Return points whose box surface is within ``margin``."""
        points = self.points(aux_state, joint_pos)
        return box_clearance(points, self.terrain_table[terrain_ids]) - self.point_radius < margin

    def forward(
        self, aux_state: torch.Tensor, joint_pos: torch.Tensor, terrain_ids: torch.Tensor
    ) -> torch.Tensor:
        """Return ``[clearance, root-frame-normal]`` for every probe point."""
        points = self.points(aux_state, joint_pos)
        boxes = nearest_box(points, self.terrain_table[terrain_ids])
        distance, normal = signed_distance(points, boxes)
        clearance = ((distance - self.point_radius) / self.reach).clamp(-1.0, 1.0)
        root_quat = aux_state[:, None, 3:7].expand(-1, self.num_points, -1)
        normal_root = matvec(quat_to_mat(root_quat).transpose(-1, -2), normal)
        fade = (1.0 - clearance).clamp(0.0, 1.0).unsqueeze(-1)
        return torch.cat((clearance, (normal_root * fade).flatten(1)), dim=-1)


__all__ = ["TerrainProbe"]
