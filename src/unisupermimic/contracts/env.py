"""The environment and actor protocols of the contract.

A task's environment is a UniLab tensor-native env that publishes the
learner's records and exposes its task-owned MDP; the actor protocol is
what the learner drives (its own :class:`unisupermimic.models.networks.Policy`
by default, or the task's). See :mod:`unisupermimic.contracts`.
"""

from __future__ import annotations

from typing import Any, Protocol, cast, runtime_checkable

import torch
from unilab.base.contracts.env import EnvProtocol

from unisupermimic.contracts.mdp import SuperMimicMdp


@runtime_checkable
class SuperMimicActor(Protocol):
    """An actor maps the observation history and goal to actions and owns its input normalizers.

    An actor is an ``nn.Module`` whose hidden layers may opt into the Muon
    optimizer through a ``muon_modules`` attribute (a sequence of submodules
    whose interior ``nn.Linear`` weights are taken); without one, the module
    itself is searched. Its forward runs inside captured CUDA graphs during
    collection and imagination: it must keep fixed shapes and must not
    synchronize with the host.
    """

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor | None) -> torch.Tensor:
        """Return actions ``(batch, action_dim)`` for observations ``(batch, history, obs_dim)``."""
        ...

    def update_normalizers(self, obs: torch.Tensor, goal: torch.Tensor | None) -> None:
        """Feed real collected observations and goals to the input normalizers.

        Called once per collected step, before the forward. It must not
        synchronize with the host when ``SuperMimicConfig.collect_graph`` is on.
        """
        ...

    def __call__(self, obs_hist: torch.Tensor, goal: torch.Tensor | None) -> torch.Tensor:
        """``nn.Module.__call__``: the forward, with the module hooks."""
        ...


class SuperMimicEnv(EnvProtocol, Protocol):
    """A UniLab tensor-native environment that also exposes its task-owned SuperMimic MDP."""

    @property
    def supermimic_mdp(self) -> SuperMimicMdp:
        """The task's differentiable heads and state codec."""
        ...


@runtime_checkable
class ExamEnv(Protocol):
    """Environment hook of BlinkMimic2-style exam worlds (``SuperMimicConfig.exam_frac``)."""

    def enable_supermimic_exams(self, num_rows: int) -> None:
        """Turn the last ``num_rows`` rows into exam worlds and reset them; run eagerly once."""
        ...


@runtime_checkable
class MarginExamEnv(ExamEnv, Protocol):
    """The exam hooks of the exams-v2 margin mode (``SuperMimicConfig.exam_margin``)."""

    def configure_supermimic_exam_margin(self, *, frontier_frac: float, fail_ema: float) -> None:
        """Turn margin mode on before any reset-segment capture."""
        ...

    def refresh_supermimic_exam_clips(self, num_rows: int) -> torch.Tensor:
        """Re-select the exam clips; return the mean failure EMA of the selected clips."""
        ...


def get_supermimic_mdp(env: Any) -> SuperMimicMdp:
    """Return the injected task MDP, failing closed for unsupported envs."""
    mdp = getattr(env, "supermimic_mdp", None)
    if mdp is None:
        raise TypeError(f"{type(env).__name__} does not provide the SuperMimic MDP contract")
    return cast(SuperMimicMdp, mdp)


__all__ = [
    "ExamEnv",
    "MarginExamEnv",
    "SuperMimicActor",
    "SuperMimicEnv",
    "get_supermimic_mdp",
]
