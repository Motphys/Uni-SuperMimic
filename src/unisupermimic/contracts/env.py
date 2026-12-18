"""The environment and actor protocols of the contract.

A task's environment is a tensor-native env that publishes the learner's
records and exposes its task-owned MDP; the actor protocol is what the learner
drives (its own :class:`unisupermimic.models.networks.Policy` by default, or
the task's). The protocols are structural and name no framework: nothing is
imported from UniLab, and an adapter around any batched environment provides
them. See :mod:`unisupermimic.contracts`.
"""

from __future__ import annotations

from typing import Any, Protocol, cast, runtime_checkable

import torch

from unisupermimic.contracts.mdp import SuperMimicMdp


@runtime_checkable
class SuperMimicActor(Protocol):
    """An actor maps the observation history and goal to actions.

    An actor is an ``nn.Module`` whose hidden layers may opt into the Muon
    optimizer through a ``muon_modules`` attribute (a sequence of submodules
    whose interior ``nn.Linear`` weights are taken; without one, the module
    itself is searched, and Muon needs at least three ``nn.Linear`` layers to
    find), or select exact weights with a ``muon_parameters()`` method. Its
    forward runs inside captured CUDA graphs during collection and
    imagination: it must keep fixed shapes and must not synchronize with the
    host. An actor with input normalizers may also define
    ``update_normalizers(obs, goal)``; the learner calls it once per collected
    step before the forward when it exists. An actor that declares
    ``uses_aux = True`` instead receives ``forward(obs_hist, goal, aux)`` and
    ``update_normalizers(obs, goal, aux)`` in collection and imagination.

    An actor may also define ``auxiliary_loss()`` returning one loss per row of
    its latest forward. During imagination the learner calls it after every
    actor forward and adds the sum over the horizon to the policy objective.
    The actor owns the loss graph: for example, latent alignment can detach its
    target and every non-visual input so its gradient updates only the visual
    encoder. ``auxiliary_stats()`` may return a mapping of named tensors from
    the latest forward; the learner logs their detached means. Both hooks must
    keep fixed shapes and avoid host synchronization on CUDA-graph paths.
    """

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor | None) -> torch.Tensor:
        """Return actions ``(batch, action_dim)`` for observations ``(batch, history, obs_dim)``."""
        ...

    def __call__(self, obs_hist: torch.Tensor, goal: torch.Tensor | None) -> torch.Tensor:
        """``nn.Module.__call__``: the forward, with the module hooks."""
        ...


class SuperMimicState(Protocol):
    """What the learner reads from an environment state: its ``info`` mapping.

    :meth:`SuperMimicEnv.init_state` and :meth:`SuperMimicEnv.step` return it.
    The learner looks the ``supermimic_state`` record (and, after a step, the
    ``supermimic`` one) up in ``info`` and reads nothing else, so any state
    object carries the contract: a UniLab ``EnvState``, a dataclass an adapter
    builds around another framework's step result, or a test double.
    """

    @property
    def info(self) -> dict[str, Any]:
        """The record mapping; the two SuperMimic keys hold ``(num_envs, ...)`` tensors."""
        ...


class SuperMimicEnv(Protocol):
    """A tensor-native environment that publishes the learner's records and exposes its MDP.

    The protocol is structural and names no framework. A UniLab environment has
    these members as it is, and an adapter around any other batched environment
    only has to provide them: the library imports nothing from UniLab and does
    not need it installed. The learner's acceleration (CUDA-graph replay of every
    update, device-side statistics, asynchronous metric reads) does not depend on
    what runs behind :meth:`step`; the library guide lists what an adapter does
    to keep the collect step free of host synchronization.
    """

    @property
    def num_envs(self) -> int:
        """The number of batched environments, the rows of every record tensor."""
        ...

    @property
    def device(self) -> torch.device:
        """The device of the actions the environment takes and of the records it publishes."""
        ...

    @property
    def state(self) -> SuperMimicState | None:
        """The current state, whose ``info`` carries the ``supermimic_state`` record.

        ``None`` before :meth:`init_state` has run.
        """
        ...

    def init_state(self) -> SuperMimicState:
        """Reset every environment and return the state at the episode starts."""
        ...

    def step(self, actions: torch.Tensor) -> SuperMimicState:
        """Advance every environment by one control step.

        The returned state's ``info`` carries the transition record of the step
        (its landing state is the state before the reset of the rows whose
        ``done`` is set) and the ``supermimic_state`` record of what follows.
        """
        ...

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
    "SuperMimicState",
    "get_supermimic_mdp",
]
