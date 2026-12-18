"""Reference-obstacle discovery and PHP-style crossing scores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch


@dataclass(frozen=True)
class CrossingCfg:
    gap: float = 0.5
    """Seconds the reference can be off its boxes without leaving an obstacle."""
    beyond: float = 0.5
    """Metres beyond the reference exit, along its exit direction, required to cross."""


class Obstacles(NamedTuple):
    """Padded obstacle spans for a batch of reference paths."""

    exists: torch.Tensor
    first: torch.Tensor
    last: torch.Tensor
    boxes: torch.Tensor
    exit_point: torch.Tensor
    exit_heading: torch.Tensor


def _box_top(boxes: torch.Tensor) -> torch.Tensor:
    return boxes[..., 2] + 0.5 * boxes[..., 9]


def footprint(points_xy: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Return whether each ``(B, P, 2)`` point is over each ``(B, K, 10)`` box."""
    if points_xy.ndim != 3 or points_xy.shape[-1] != 2:
        raise ValueError("points_xy must have shape (batch, points, 2)")
    if boxes.ndim != 3 or boxes.shape[-1] != 10:
        raise ValueError("boxes must have shape (batch, boxes, 10)")
    if points_xy.shape[0] != boxes.shape[0]:
        raise ValueError("points_xy and boxes must have the same batch size")
    relative = points_xy.unsqueeze(2) - boxes[:, None, :, :2]
    quaternion = boxes[:, None, :, 3:7]
    w, z = quaternion[..., 0], quaternion[..., 3]
    cos, sin = w * w - z * z, 2.0 * w * z
    local_x = cos * relative[..., 0] + sin * relative[..., 1]
    local_y = -sin * relative[..., 0] + cos * relative[..., 1]
    half_size = 0.5 * boxes[:, None, :, 7:9]
    inside = (local_x.abs() <= half_size[..., 0]) & (local_y.abs() <= half_size[..., 1])
    return inside & (_box_top(boxes) > 0.0)[:, None, :]


def find_obstacles(
    path: torch.Tensor,
    lengths: torch.Tensor,
    boxes: torch.Tensor,
    gap: int,
) -> Obstacles:
    """Group reference box-footprint frames into obstacles, allowing ``gap`` frames off."""
    if path.ndim != 3 or path.shape[-1] != 2:
        raise ValueError("path must have shape (clips, frames, 2)")
    if lengths.shape != (path.shape[0],):
        raise ValueError("lengths must have one entry per clip")
    if boxes.ndim != 3 or boxes.shape[0] != path.shape[0] or boxes.shape[-1] != 10:
        raise ValueError("boxes must have shape (clips, boxes, 10)")
    if gap < 0:
        raise ValueError("gap must be non-negative")
    if bool(((lengths < 1) | (lengths > path.shape[1])).any()):
        raise ValueError("every path length must be in [1, frames]")

    num_clips, num_frames = path.shape[:2]
    frames = torch.arange(num_frames, device=path.device)
    above = footprint(path, boxes) & (frames < lengths[:, None])[..., None]
    spans: list[list[tuple[int, int]]] = []
    for clip_above in above.any(dim=-1).cpu():
        on = clip_above.nonzero().flatten()
        cuts = ((on[1:] - on[:-1]) > gap + 1).nonzero().flatten() + 1
        groups = torch.tensor_split(on, cuts.tolist()) if on.numel() > 0 else ()
        spans.append([(int(group[0]), int(group[-1])) for group in groups])

    most = max((len(clip_spans) for clip_spans in spans), default=0)
    shape = (num_clips, most)
    obstacles = Obstacles(
        exists=torch.zeros(shape, dtype=torch.bool, device=path.device),
        first=torch.zeros(shape, dtype=torch.long, device=path.device),
        last=torch.zeros(shape, dtype=torch.long, device=path.device),
        boxes=torch.zeros(*shape, boxes.shape[1], dtype=torch.bool, device=path.device),
        exit_point=torch.zeros(*shape, 2, device=path.device),
        exit_heading=torch.zeros(*shape, 2, device=path.device),
    )
    half = max(gap // 2, 1)
    for clip, clip_spans in enumerate(spans):
        final = int(lengths[clip]) - 1
        for slot, (first, last) in enumerate(clip_spans):
            after = min(last + 1, final)
            heading = path[clip, min(after + half, final)] - path[clip, max(after - half, 0)]
            if heading.norm() < 1e-3:
                heading = path[clip, after] - path[clip, first]
            obstacles.exists[clip, slot] = True
            obstacles.first[clip, slot] = first
            obstacles.last[clip, slot] = last
            obstacles.boxes[clip, slot] = above[clip, first : last + 1].any(dim=0)
            obstacles.exit_point[clip, slot] = path[clip, after]
            obstacles.exit_heading[clip, slot] = heading / heading.norm().clamp(min=1e-6)
    return obstacles


class Crossings:
    """Track which discovered obstacles each robot has entered and then exited."""

    def __init__(self, obstacles: Obstacles, boxes: torch.Tensor, beyond: float = 0.5) -> None:
        if beyond < 0.0:
            raise ValueError("beyond must be non-negative")
        self._obstacles = obstacles
        self._boxes = boxes
        self._beyond = beyond
        self._entered = torch.zeros_like(obstacles.exists)
        self._crossed = torch.zeros_like(obstacles.exists)

    def update(self, robot_xy: torch.Tensor, active: torch.Tensor | None = None) -> None:
        """Record active robot positions in the same local frame as their boxes."""
        if robot_xy.ndim != 2 or robot_xy.shape[-1] != 2:
            raise ValueError("robot_xy must have shape (batch, 2)")
        if active is None:
            active = torch.ones(robot_xy.shape[0], dtype=torch.bool, device=robot_xy.device)
        obstacles = self._obstacles
        above = footprint(robot_xy[:, None], self._boxes)[:, 0]
        on = (above[:, None, :] & obstacles.boxes).any(dim=-1)
        past = robot_xy[:, None] - obstacles.exit_point
        past = (past * obstacles.exit_heading).sum(dim=-1) >= self._beyond
        live = active[:, None] & obstacles.exists
        self._entered |= live & on
        self._crossed |= live & self._entered & ~on & past

    @property
    def count(self) -> torch.Tensor:
        return self._obstacles.exists.sum(dim=-1)

    @property
    def crossed(self) -> torch.Tensor:
        return self._crossed.sum(dim=-1)

    @property
    def crossed_mask(self) -> torch.Tensor:
        bits = 2 ** torch.arange(self._crossed.shape[1], device=self._crossed.device)
        return (self._crossed.long() * bits).sum(dim=-1)


__all__ = ["CrossingCfg", "Crossings", "Obstacles", "find_obstacles", "footprint"]
