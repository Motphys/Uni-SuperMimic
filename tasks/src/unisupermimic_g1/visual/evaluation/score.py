"""Official crossing-score aggregation, separate from motion tracking return."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import torch


def crossed_all_on_feet(
    crossed: torch.Tensor, obstacle_count: torch.Tensor, on_feet: torch.Tensor
) -> torch.Tensor:
    """Return the official per-episode success predicate."""
    if not (crossed.shape == obstacle_count.shape == on_feet.shape):
        raise ValueError("crossed, obstacle_count and on_feet must have the same shape")
    has_obstacles = obstacle_count > 0
    return has_obstacles & (crossed == obstacle_count) & on_feet.to(torch.bool)


def score_checkpoint(
    crossed: torch.Tensor, obstacle_count: torch.Tensor, on_feet: torch.Tensor
) -> float:
    """Return successful obstacle-episode count as a Python float."""
    return float(crossed_all_on_feet(crossed, obstacle_count, on_feet).sum().item())


def average_clock_commander(clock: float, commander: float) -> float:
    """Average the two required command modes for one checkpoint."""
    return 0.5 * (clock + commander)


def last_four_checkpoint_mean(results: Mapping[str, Iterable[float]]) -> dict[str, float]:
    """Average the final four checkpoint values for each command mode."""
    output: dict[str, float] = {}
    for mode, values in results.items():
        values = list(values)
        if not values:
            raise ValueError(f"no results for command mode {mode!r}")
        output[mode] = sum(values[-4:]) / min(4, len(values))
    return output


__all__ = [
    "average_clock_commander",
    "crossed_all_on_feet",
    "last_four_checkpoint_mean",
    "score_checkpoint",
]
