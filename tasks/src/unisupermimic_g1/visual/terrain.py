"""Differentiable analytic box-terrain clearance and normal features."""

from __future__ import annotations

import torch
import torch.nn as nn

from unisupermimic.contracts.geometry import matvec, quat_to_mat

BOX_DIM = 10
NUM_PROBES = 48
PROBE_DIM = 4 * NUM_PROBES
DEFAULT_RHO = 0.25
_FAR = 1.0e3


def padding_boxes(count: int, device: str | torch.device = "cpu") -> torch.Tensor:
    """Return ``(count,10)`` fixed-shape padding boxes parked out of reach."""
    boxes = torch.zeros(count, BOX_DIM, device=device)
    boxes[:, 2] = -_FAR
    boxes[:, 3] = 1.0
    boxes[:, 7:10] = 0.1
    return boxes


def pad_boxes(boxes: torch.Tensor, count: int) -> torch.Tensor:
    """Pad a box pool to ``count`` entries without changing its geometry."""
    if boxes.shape[0] > count:
        raise ValueError(f"{boxes.shape[0]} boxes do not fit a pool of {count}")
    return torch.cat([boxes.to(torch.float32), padding_boxes(count - boxes.shape[0], boxes.device)])


def _yaw_cos_sin(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, z = quat[..., 0], quat[..., 3]
    return w * w - z * z, 2.0 * w * z


def _to_local(points: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    rel = points - box[..., 0:3]
    cos, sin = _yaw_cos_sin(box[..., 3:7])
    x = cos * rel[..., 0] + sin * rel[..., 1]
    y = -sin * rel[..., 0] + cos * rel[..., 1]
    return torch.stack([x, y, rel[..., 2]], dim=-1)


def _box_distance(local: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    q = local.abs() - half
    return q.clamp(min=0.0).norm(dim=-1) + q.max(dim=-1).values.clamp(max=0.0)


@torch.no_grad()
def nearest_box(points: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Select the nearest box per point; the discrete choice carries no gradient."""
    local = _to_local(points.unsqueeze(2), boxes.unsqueeze(1))
    nearest = _box_distance(local, 0.5 * boxes[:, None, :, 7:10]).argmin(dim=-1)
    return boxes.gather(1, nearest.unsqueeze(-1).expand(-1, -1, BOX_DIM))


@torch.no_grad()
def box_clearance(points: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Return signed distance to the nearest box, excluding the ground plane."""
    local = _to_local(points.unsqueeze(2), boxes.unsqueeze(1))
    return _box_distance(local, 0.5 * boxes[:, None, :, 7:10]).min(dim=-1).values


def signed_distance(points: torch.Tensor, box: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return differentiable distance and outward normal of one box and the ground."""
    local = _to_local(points, box)
    q = local.abs() - 0.5 * box[..., 7:10]
    outside = q.clamp(min=0.0)
    outside_dist = outside.norm(dim=-1)
    dist = outside_dist + q.max(dim=-1).values.clamp(max=0.0)

    inside_axis = torch.nn.functional.one_hot(q.argmax(dim=-1), 3).to(q.dtype)
    direction = torch.where(
        (outside_dist > 0.0).unsqueeze(-1),
        outside / outside_dist.clamp(min=1.0e-9).unsqueeze(-1),
        inside_axis,
    )
    normal_local = direction * torch.where(local >= 0.0, 1.0, -1.0)
    cos, sin = _yaw_cos_sin(box[..., 3:7])
    normal = torch.stack(
        [
            cos * normal_local[..., 0] - sin * normal_local[..., 1],
            sin * normal_local[..., 0] + cos * normal_local[..., 1],
            normal_local[..., 2],
        ],
        dim=-1,
    )

    ground_dist = points[..., 2]
    use_ground = ground_dist < dist
    up = torch.zeros_like(normal)
    up[..., 2] = 1.0
    normal = torch.where(use_ground.unsqueeze(-1), up, normal)
    return torch.where(use_ground, ground_dist, dist), normal


def probe_features(
    points: torch.Tensor,
    radius: torch.Tensor,
    root_quat: torch.Tensor,
    boxes: torch.Tensor,
    rho: float = DEFAULT_RHO,
) -> torch.Tensor:
    """Return ``[clearance(48), root-frame normals(144)]`` for world probe points."""
    if points.ndim != 3 or points.shape[-1] != 3 or points.shape[1] != NUM_PROBES:
        raise ValueError(f"probe points must have shape (B,{NUM_PROBES},3)")
    if radius.shape not in ((NUM_PROBES,), points.shape[:2]):
        raise ValueError("probe radii must have shape (48,) or (B,48)")
    if boxes.ndim != 3 or boxes.shape[-1] != BOX_DIM:
        raise ValueError("box terrain has an incompatible shape")
    if rho <= 0.0:
        raise ValueError("probe rho must be positive")
    boxes = nearest_box(points, boxes)
    dist, normal = signed_distance(points, boxes)
    clearance = ((dist - radius) / rho).clamp(-1.0, 1.0)
    root_rotation = quat_to_mat(root_quat[:, None].expand(-1, NUM_PROBES, -1))
    fade = (1.0 - clearance).clamp(0.0, 1.0).unsqueeze(-1)
    normal_b = matvec(root_rotation.transpose(-1, -2), normal) * fade
    return torch.cat([clearance, normal_b.flatten(1)], dim=-1)


class TerrainProbe(nn.Module):
    """Pose 48 body-local collision-sphere centers and produce 192 terrain features."""

    _point_body: torch.Tensor
    _point_local: torch.Tensor
    _point_radius: torch.Tensor

    def __init__(
        self,
        point_body: torch.Tensor,
        point_local: torch.Tensor,
        point_radius: torch.Tensor,
        rho: float = DEFAULT_RHO,
    ) -> None:
        super().__init__()
        if point_body.shape != (NUM_PROBES,) or point_body.dtype != torch.long:
            raise ValueError(f"point_body must be an int64 vector of {NUM_PROBES} body rows")
        if point_local.shape != (NUM_PROBES, 3) or point_radius.shape != (NUM_PROBES,):
            raise ValueError(f"expected {NUM_PROBES} local points and radii")
        if point_local.dtype != torch.float32 or point_radius.dtype != torch.float32:
            raise ValueError("probe local points and radii must be float32")
        if rho <= 0.0:
            raise ValueError("probe rho must be positive")
        self.rho = rho
        self.num_points = NUM_PROBES
        self.dim = PROBE_DIM
        self.register_buffer("_point_body", point_body, persistent=False)
        self.register_buffer("_point_local", point_local, persistent=False)
        self.register_buffer("_point_radius", point_radius, persistent=False)

    def points(self, body_pos: torch.Tensor, body_quat: torch.Tensor) -> torch.Tensor:
        """Return world probe positions from direct ``(B,N,3)/(B,N,4)`` body poses."""
        pos = body_pos[:, self._point_body]
        quat = body_quat[:, self._point_body]
        return pos + matvec(quat_to_mat(quat), self._point_local.expand_as(pos))

    @torch.no_grad()
    def touching(
        self,
        body_pos: torch.Tensor,
        body_quat: torch.Tensor,
        boxes: torch.Tensor,
        margin: float = 0.01,
    ) -> torch.Tensor:
        """Return which probe surfaces are within ``margin`` of a box."""
        clearance = box_clearance(self.points(body_pos, body_quat), boxes)
        return clearance - self._point_radius < margin

    def forward(
        self,
        body_pos: torch.Tensor,
        body_quat: torch.Tensor,
        boxes: torch.Tensor,
        root_quat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return differentiable ``(B,192)`` clearance/normal features."""
        if root_quat is None:
            root_quat = body_quat[:, 0]
        return probe_features(
            self.points(body_pos, body_quat), self._point_radius, root_quat, boxes, self.rho
        )


__all__ = [
    "BOX_DIM",
    "DEFAULT_RHO",
    "NUM_PROBES",
    "PROBE_DIM",
    "TerrainProbe",
    "box_clearance",
    "nearest_box",
    "pad_boxes",
    "padding_boxes",
    "probe_features",
    "signed_distance",
]
