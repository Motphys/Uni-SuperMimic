"""Configuration constants for the visual parkour application."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_PARKOUR16_ITERATIONS = 100_001


@dataclass(frozen=True)
class VisualParkourConfig:
    """Faithful PHP5/Parkour16 task-side defaults."""

    sim_dt: float = 0.005
    control_dt: float = 0.02
    decimation: int = 4
    history_length: int = 10
    proprio_dim: int = 93
    direction_dim: int = 15
    latent_dim: int = 32
    depth_feature_dim: int = 128
    actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
    critic_hidden_dims: tuple[int, ...] = (256, 128)
    wm_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
    wm_batch: int = 2048
    wm_batches: int = 10
    wm_window: int = 8
    horizon: int = 32
    gamma: float = 0.99
    lam: float = 0.95
    learning_rate: float = 2.0e-4
    replay_ratio: float = 16.0
    buffer_steps: int = 1000
    action_noise_std: float = 0.1
    latent_bc_weight: float = 0.1
    probe_reach: float = 0.25

    def __post_init__(self) -> None:
        """Reject invalid dimensions early."""
        if self.control_dt != self.sim_dt * self.decimation:
            raise ValueError("control_dt must equal sim_dt * decimation")
        if self.history_length <= 0 or self.latent_dim <= 0 or self.direction_dim <= 0:
            raise ValueError("history_length, latent_dim and direction_dim must be positive")
        if self.latent_bc_weight < 0.0:
            raise ValueError("latent_bc_weight must be non-negative")


def visual_utd(
    num_envs: int,
    settings: VisualParkourConfig,
    *,
    wm_batch: int | None = None,
    wm_batches: int | None = None,
    wm_window: int | None = None,
) -> float:
    """Return the transition-level UTD for the effective visual workload.

    ``wm_window`` counts predicted transitions, not sampled state frames.  The
    learner samples ``wm_batches * wm_batch`` windows and scores every one of
    their ``wm_window`` transitions per iteration, so the denominator must use
    the same quantity when converting the requested replay ratio to collection
    steps.
    """
    effective_batch = settings.wm_batch if wm_batch is None else wm_batch
    effective_batches = settings.wm_batches if wm_batches is None else wm_batches
    effective_window = settings.wm_window if wm_window is None else wm_window
    if isinstance(num_envs, bool) or num_envs <= 0:
        raise ValueError("num_envs must be a positive integer")
    if min(effective_batch, effective_batches, effective_window) <= 0:
        raise ValueError("wm_batch, wm_batches and wm_window must be positive")
    if settings.replay_ratio <= 0.0:
        raise ValueError("replay_ratio must be positive")
    return (
        num_envs * settings.replay_ratio / (effective_batches * effective_batch * effective_window)
    )


def vector_steps_for_iterations(
    iterations: int, utd: float, *, collect_once_per_iteration: bool = False
) -> int:
    """Return collected vector steps for the selected update schedule."""
    if isinstance(iterations, bool) or iterations < 0:
        raise ValueError("iterations must be a non-negative integer")
    if utd <= 0.0:
        raise ValueError("utd must be positive")
    if collect_once_per_iteration:
        return iterations
    # The legacy learner adds 1 / utd each iteration and collects its integer part.
    # A small tolerance avoids losing an exact integer to binary rounding.
    import math

    return math.floor(iterations / utd + 1.0e-9)


def iterations_for_vector_steps(
    vector_steps: int, utd: float, *, collect_once_per_iteration: bool = False
) -> int:
    """Return the smallest iteration count collecting at least ``vector_steps``."""
    if isinstance(vector_steps, bool) or vector_steps <= 0:
        raise ValueError("vector_steps must be a positive integer")
    if utd <= 0.0:
        raise ValueError("utd must be positive")
    if collect_once_per_iteration:
        return vector_steps
    import math

    iterations = max(1, math.ceil(vector_steps * utd))
    while vector_steps_for_iterations(iterations, utd) < vector_steps:
        iterations += 1
    return iterations


def scheduled_update_count(
    iterations: int,
    utd: float,
    *,
    collect_once_per_iteration: bool,
    start_iteration: int = 0,
) -> int:
    """Count learner updates in a run segment using the official fractional schedule."""
    if isinstance(iterations, bool) or iterations < 0:
        raise ValueError("iterations must be a non-negative integer")
    if isinstance(start_iteration, bool) or start_iteration < 0:
        raise ValueError("start_iteration must be a non-negative integer")
    if utd <= 0.0:
        raise ValueError("utd must be positive")
    if not collect_once_per_iteration:
        return iterations
    credit = 1.0
    for _ in range(start_iteration):
        updates = int(credit)
        credit += utd - updates
    total = 0
    for _ in range(iterations):
        updates = int(credit)
        credit += utd - updates
        total += updates
    return total


__all__ = [
    "DEFAULT_PARKOUR16_ITERATIONS",
    "VisualParkourConfig",
    "iterations_for_vector_steps",
    "scheduled_update_count",
    "vector_steps_for_iterations",
    "visual_utd",
]
