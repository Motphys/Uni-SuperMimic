"""Differentiable signed-distance queries for yaw-only box terrain.

A box is ``[center(3), quaternion_wxyz(4), full_size(3)]``. Sets are padded
with boxes far below the ground so every batch row has a fixed shape.
"""

from __future__ import annotations

import torch

BOX_DIM = 10
_FAR = 1.0e3


def padding_boxes(count: int, device: str | torch.device = "cpu") -> torch.Tensor:
    """Return ``count`` unreachable padding boxes."""
    if isinstance(count, bool) or count < 0:
        raise ValueError(f"count must be non-negative, got {count!r}")
    boxes = torch.zeros(count, BOX_DIM, device=device)
    boxes[:, 2] = -_FAR
    boxes[:, 3] = 1.0
    boxes[:, 7:10] = 0.1
    return boxes


def pad_boxes(boxes: torch.Tensor, count: int) -> torch.Tensor:
    """Pad an ``(N, 10)`` box table to ``count`` rows."""
    if boxes.ndim != 2 or boxes.shape[-1] != BOX_DIM:
        raise ValueError(f"boxes must have shape (N, {BOX_DIM}), got {tuple(boxes.shape)}")
    if boxes.shape[0] > count:
        raise ValueError(f"{boxes.shape[0]} boxes do not fit a pool of {count}")
    return torch.cat((boxes.to(torch.float32), padding_boxes(count - boxes.shape[0], boxes.device)))


def _yaw_cos_sin(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cosine and sine of a z-axis quaternion's yaw."""
    w, z = quat[..., 0], quat[..., 3]
    return w * w - z * z, 2.0 * w * z


def _to_local(points: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    """Transform points into a yaw-only box frame."""
    rel = points - box[..., 0:3]
    cos, sin = _yaw_cos_sin(box[..., 3:7])
    return torch.stack(
        (
            cos * rel[..., 0] + sin * rel[..., 1],
            -sin * rel[..., 0] + cos * rel[..., 1],
            rel[..., 2],
        ),
        dim=-1,
    )


def _box_distance(local: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    """Signed distance from box-frame points to an axis-aligned box."""
    q = local.abs() - half
    return q.clamp(min=0.0).norm(dim=-1) + q.max(dim=-1).values.clamp(max=0.0)


@torch.no_grad()
def nearest_box(points: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Select the nearest box for every ``(B, P, 3)`` point without gradients."""
    local = _to_local(points.unsqueeze(2), boxes.unsqueeze(1))
    nearest = _box_distance(local, 0.5 * boxes[:, None, :, 7:10]).argmin(dim=-1)
    return boxes.gather(1, nearest.unsqueeze(-1).expand(-1, -1, BOX_DIM))


@torch.no_grad()
def box_clearance(points: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Return nearest-box signed distance, excluding the ground plane."""
    local = _to_local(points.unsqueeze(2), boxes.unsqueeze(1))
    return _box_distance(local, 0.5 * boxes[:, None, :, 7:10]).min(dim=-1).values


def signed_distance(points: torch.Tensor, box: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return signed distance and outward normal to a box or ground plane.

    The distance is differentiable with respect to ``points``. Discrete surface
    selection is intentionally piecewise, matching the reference implementation.
    """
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
        (
            cos * normal_local[..., 0] - sin * normal_local[..., 1],
            sin * normal_local[..., 0] + cos * normal_local[..., 1],
            normal_local[..., 2],
        ),
        dim=-1,
    )
    ground_dist = points[..., 2]
    use_ground = ground_dist < dist
    up = torch.zeros_like(normal)
    up[..., 2] = 1.0
    normal = torch.where(use_ground.unsqueeze(-1), up, normal)
    return torch.where(use_ground, ground_dist, dist), normal


def _top(boxes: torch.Tensor) -> torch.Tensor:
    """Return top-face heights for boxes."""
    return boxes[..., 2] + 0.5 * boxes[..., 9]


def footprint(points_xy: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Return ``(B, P, K)`` footprint membership for ground-plane points."""
    points = torch.cat((points_xy, torch.zeros_like(points_xy[..., :1])), dim=-1)
    local = _to_local(points.unsqueeze(2), boxes.unsqueeze(1))
    inside = (local[..., :2].abs() <= 0.5 * boxes[:, None, :, 7:9]).all(dim=-1)
    return inside & (_top(boxes) > 0.0)[:, None, :]


def height(points_xy: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Return the tallest terrain surface under every ground-plane query."""
    top = _top(boxes)[:, None, :]
    inside = footprint(points_xy, boxes)
    return torch.where(inside, top, torch.zeros_like(top)).max(dim=-1).values


__all__ = [
    "BOX_DIM",
    "box_clearance",
    "footprint",
    "height",
    "nearest_box",
    "pad_boxes",
    "padding_boxes",
    "signed_distance",
]
