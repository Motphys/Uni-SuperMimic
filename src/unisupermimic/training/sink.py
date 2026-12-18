"""What :meth:`unisupermimic.training.learner.SuperMimicLearner.train` reports to.

``TrainingSink`` is the logging contract: a run's status lines, one
``IterationReport`` per completed iteration, the checkpoints written and the
run's end. ``LogPeriod`` carries the means over one ``RunConfig.log_every``
period. Logging and file output live in sinks (``SilentSink`` reports
nothing; :class:`unisupermimic.training.logger.SuperMimicLogger` is the
reference one), so the learner itself writes nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from unisupermimic.config import RunConfig


@dataclass(frozen=True)
class LogPeriod:
    """Means over one ``RunConfig.log_every`` period, closed by the report that carries it."""

    metric_means: dict[str, float]
    collect_means: dict[str, float]
    iterations_per_second: float


@dataclass(frozen=True)
class IterationReport:
    """One completed iteration, delivered by :meth:`SuperMimicLearner.train`."""

    iteration: int
    wall_time: float
    sim_steps: int
    collect_steps: int
    learning_rate: float
    metrics: dict[str, float]
    policy_updated: bool
    collect: dict[str, float | None]
    exam_fail_ema: float | None
    collect_time: float
    learn_time: float
    iteration_time: float
    period: LogPeriod | None
    wm_time: float = 0.0
    pi_time: float = 0.0


class TrainingSink(Protocol):
    """What :meth:`SuperMimicLearner.train` reports to; logging and file output live here."""

    def start(
        self, run: RunConfig, *, num_envs: int, start_iteration: int, wm_only_iterations: int
    ) -> None:
        """A run over ``num_envs`` environments starts at ``start_iteration``."""
        ...

    def on_status(self, status: str) -> None:
        """Report a human-readable status line."""

    def on_warmup_done(self) -> None:
        """The warm-up collection is over; the measured training window starts."""
        ...

    def on_iteration(self, report: IterationReport) -> None:
        """Report one completed iteration (its metrics are on the host)."""

    def on_checkpoint(self, path: Path) -> None:
        """Report the path of a checkpoint that was just written."""

    def finish(self) -> None:
        """The run ended normally."""

    def close(self) -> None:
        """Release the sink's resources; also called when the run raised."""


class SilentSink:
    """A sink that reports nothing; the default of :meth:`SuperMimicLearner.train`."""

    def start(
        self, run: RunConfig, *, num_envs: int, start_iteration: int, wm_only_iterations: int
    ) -> None:
        """Accept the run description."""
        del run, num_envs, start_iteration, wm_only_iterations

    def on_status(self, status: str) -> None:
        """Ignore the status."""
        del status

    def on_warmup_done(self) -> None:
        """Ignore the warm-up end."""

    def on_iteration(self, report: IterationReport) -> None:
        """Ignore the report."""
        del report

    def on_checkpoint(self, path: Path) -> None:
        """Ignore the checkpoint."""
        del path

    def finish(self) -> None:
        """Do nothing."""

    def close(self) -> None:
        """Do nothing."""


__all__ = [
    "IterationReport",
    "LogPeriod",
    "SilentSink",
    "TrainingSink",
]
