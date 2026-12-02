"""The differentiable MDP heads a task owns and the state codec they read.

Every method broadcasts over leading batch dimensions, runs on real and on
imagined states alike, and must be differentiable where the imagination
needs gradients (see :mod:`unisupermimic.contracts`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch

from unisupermimic.contracts.schema import Aux, TensorSpec

if TYPE_CHECKING:
    from unisupermimic.contracts.codec import StateCodec


@runtime_checkable
class SuperMimicMdp(Protocol):
    """Differentiable task heads and the state codec a task owns.

    Every method broadcasts over leading batch dimensions, runs on real and on
    imagined states alike, and must be differentiable where the imagination
    needs gradients (``observe``, ``goal``, ``reward``, ``soft_termination``,
    ``critic_features`` and the codec).
    """

    @property
    def codec(self) -> StateCodec:
        """The state codec (see :mod:`unisupermimic.contracts.codec`)."""
        ...

    @property
    def context_dim(self) -> int:
        """Width of the per-environment context ``xi``."""
        ...

    @property
    def obs_dim(self) -> int:
        """Width of one frame returned by :meth:`observe`."""
        ...

    @property
    def goal_dim(self) -> int:
        """Width of :meth:`goal`, or 0 when the actor takes no goal."""
        ...

    @property
    def max_step_reward(self) -> float:
        """The largest per-step reward; only used to normalize logged statistics."""
        ...

    @property
    def history_length(self) -> int:
        """Observation frames the actor consumes (the learner keeps this history)."""
        ...

    @property
    def uses_previous_action(self) -> bool:
        """Whether the heads read the previous action; publishes and stores ``a_prev`` when true."""
        ...

    @property
    def aux_schema(self) -> Mapping[str, TensorSpec]:
        """Per-step task tensors (e.g. a motion frame index) stored in replay and passed to the heads."""
        ...

    def advance_aux(self, aux: Aux) -> Aux:
        """Return ``aux`` one imagined step later."""
        ...

    def observe(
        self, state: Any, previous_action: torch.Tensor | None, context: torch.Tensor, aux: Aux
    ) -> torch.Tensor:
        """Return one frame of observation for the actor history."""
        ...

    def add_noise(self, obs: torch.Tensor) -> torch.Tensor:
        """Corrupt an observation batch the way the real sensors are."""
        ...

    def goal(self, state: Any, aux: Aux) -> torch.Tensor | None:
        """Return the current-step goal input of the actor, or ``None`` without one."""
        ...

    def reward(
        self, state: Any, aux: Aux, action: torch.Tensor, previous_action: torch.Tensor | None
    ) -> torch.Tensor:
        """Return the task reward of ``(state, action)``."""
        ...

    def soft_termination(self, state: Any, aux: Aux) -> torch.Tensor:
        """Return the differentiable termination probability of ``state`` in ``[0, 1]``."""
        ...

    def critic_features(
        self, state: Any, aux: Aux, normalized_context: torch.Tensor
    ) -> torch.Tensor:
        """Return the privileged critic input of ``state``."""
        ...

    def normalize_context(self, context: torch.Tensor) -> torch.Tensor:
        """Return the context normalized for the world model and critic."""
        ...

    def valid_imagination_start(self, state: Any, aux: Aux, horizon: int) -> torch.Tensor:
        """Return whether an imagination of ``horizon`` steps may start at each state."""
        ...

    def to(self, device: str | torch.device) -> "SuperMimicMdp":
        """Return a copy on ``device`` for a learner that runs off the environment device."""
        ...


class MdpBase:
    """Default MDP members for a task without goal, previous action, auxiliary tensors or clip ends."""

    uses_previous_action: bool = False
    goal_dim: int = 0

    @property
    def aux_schema(self) -> Mapping[str, TensorSpec]:
        """No auxiliary tensors."""
        return {}

    def advance_aux(self, aux: Aux) -> Aux:
        """Nothing to advance."""
        del aux
        return {}

    def goal(self, state: Any, aux: Aux) -> torch.Tensor | None:
        """No goal input."""
        del state, aux
        return None

    def valid_imagination_start(self, state: Any, aux: Aux, horizon: int) -> torch.Tensor:
        """Every start is valid."""
        del horizon
        source = next(iter(aux.values())) if aux else state[0]
        return torch.ones(source.shape[0], dtype=torch.bool, device=source.device)


__all__ = [
    "MdpBase",
    "SuperMimicMdp",
]
