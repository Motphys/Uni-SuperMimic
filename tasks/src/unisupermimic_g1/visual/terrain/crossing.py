"""Official-style discrete obstacle crossing bookkeeping."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .boxes import footprint


@dataclass
class Obstacles:
    """Obstacle spans extracted from a reference XY path."""

    exists: torch.Tensor
    first: torch.Tensor
    last: torch.Tensor
    boxes: torch.Tensor
    exit_point: torch.Tensor
    exit_heading: torch.Tensor


def find_obstacles(
    path: torch.Tensor, lengths: torch.Tensor, boxes: torch.Tensor, gap: int = 25
) -> Obstacles:
    """Group contiguous box-footprint spans into obstacles."""
    if path.ndim != 3 or path.shape[-1] != 2 or boxes.ndim != 3 or boxes.shape[-1] != 10:
        raise ValueError("path must be (B,T,2) and boxes must be (B,K,10)")
    batch, steps = path.shape[:2]
    frames = torch.arange(steps, device=path.device)
    above = footprint(path, boxes) & (frames < lengths[:, None])[..., None]
    obstacle_lists: list[list[tuple[int, int]]] = []
    for clip_above in above.any(dim=-1).cpu():
        active = clip_above.nonzero().flatten()
        cuts = ((active[1:] - active[:-1]) > gap + 1).nonzero().flatten() + 1
        groups = torch.tensor_split(active, cuts.tolist()) if active.numel() > 0 else ()
        obstacle_lists.append([(int(group[0]), int(group[-1])) for group in groups])

    max_count = max((len(spans) for spans in obstacle_lists), default=0)
    exists = torch.zeros(batch, max_count, dtype=torch.bool, device=path.device)
    first = torch.zeros(batch, max_count, dtype=torch.long, device=path.device)
    last = torch.zeros_like(first)
    used_boxes = torch.zeros(batch, max_count, boxes.shape[1], dtype=torch.bool, device=path.device)
    exit_point = torch.zeros(batch, max_count, 2, device=path.device)
    exit_heading = torch.zeros_like(exit_point)
    half = max(gap // 2, 1)
    for row, spans in enumerate(obstacle_lists):
        final = int(lengths[row]) - 1
        for index, (begin, end) in enumerate(spans):
            after = min(end + 1, final)
            direction = path[row, min(after + half, final)] - path[row, max(after - half, 0)]
            if direction.norm() < 1.0e-3:
                direction = path[row, after] - path[row, begin]
            exists[row, index] = True
            first[row, index], last[row, index] = begin, end
            used_boxes[row, index] = above[row, begin : end + 1].any(dim=0)
            exit_point[row, index] = path[row, after]
            exit_heading[row, index] = direction / direction.norm().clamp(min=1.0e-6)
    return Obstacles(exists, first, last, used_boxes, exit_point, exit_heading)


class Crossings:
    """Track entered-and-exited obstacles for a batch of trajectories."""

    def __init__(self, obstacles: Obstacles, boxes: torch.Tensor, beyond: float = 0.5) -> None:
        self.obstacles = obstacles
        self.boxes = boxes
        self.beyond = beyond
        self._entered = torch.zeros_like(obstacles.exists)
        self._crossed = torch.zeros_like(obstacles.exists)

    @property
    def count(self) -> torch.Tensor:
        return self.obstacles.exists.sum(-1)

    @property
    def crossed(self) -> torch.Tensor:
        return self._crossed.sum(-1)

    @property
    def crossed_mask(self) -> torch.Tensor:
        if self._crossed.shape[-1] == 0:
            return torch.zeros(
                self._crossed.shape[0], dtype=torch.long, device=self._crossed.device
            )
        weights = (1 << torch.arange(self._crossed.shape[-1], device=self._crossed.device)).long()
        return (self._crossed * weights).sum(-1)

    def update(self, robot_xy: torch.Tensor, active: torch.Tensor) -> None:
        """Advance crossing state using the current robot XY position."""
        if self._crossed.shape[-1] == 0:
            return
        above = footprint(robot_xy[:, None, :], self.boxes)[:, 0]
        touching_obstacle = (above[:, None, :] & self.obstacles.boxes).any(-1)
        active_obstacles = self.obstacles.exists & active[:, None]
        self._entered |= touching_obstacle & active_obstacles
        distance = robot_xy[:, None, :] - self.obstacles.exit_point
        beyond = (distance * self.obstacles.exit_heading).sum(-1) >= self.beyond
        self._crossed |= self._entered & ~touching_obstacle & beyond & active_obstacles


__all__ = ["Crossings", "Obstacles", "find_obstacles"]
