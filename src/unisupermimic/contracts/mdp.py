"""The differentiable MDP heads a task owns and the state codec they read.

A task implements two things: its state ``codec`` and its ``reward``. Every other
head has a default in :class:`MdpBase` that a task overrides when it has the
corresponding input. Every method broadcasts over leading batch dimensions, runs
on real and on imagined states alike, and must be differentiable where the
imagination needs gradients (see :mod:`unisupermimic.contracts`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

import torch
import torch.nn as nn

from unisupermimic.contracts.codec import state_batch_size, state_device
from unisupermimic.contracts.schema import Aux, TensorSpec

if TYPE_CHECKING:
    from unisupermimic.contracts.codec import StateCodec


@runtime_checkable
class SuperMimicMdp(Protocol):
    """The task heads the learner calls, on real and on imagined states alike.

    Only ``codec`` and :meth:`reward` are required; :class:`MdpBase` provides the
    defaults of everything else. The methods run inside compiled functions and
    captured CUDA graphs: fixed shapes, no host synchronization, and random draws
    from torch's default generator on the task's device.
    """

    @property
    def codec(self) -> StateCodec:
        """The state codec (see :mod:`unisupermimic.contracts.codec`)."""
        ...

    @property
    def context_dim(self) -> int:
        """Width of the per-environment context ``xi``; ``0`` when the task has none."""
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
        """Per-step task tensors (e.g. a motion frame index) stored in replay and passed to the heads.

        A head receives each of them batched like ``state``: one entry per state,
        keeping the shape of its ``TensorSpec``, whether the batch is a replay
        sample, the environment's worlds or the critic's imagined rollout.
        """
        ...

    aux_advance_reads_step: bool
    """Whether :meth:`advance_aux` reads the imagined step (``next_state``, ``action``)."""

    def advance_aux(self, aux: Aux) -> Aux:
        """Return ``aux`` one imagined step later.

        A task whose auxiliary tensors change with the imagined trajectory sets
        ``aux_advance_reads_step = True`` and widens its signature to accept the
        imagined step (``**step``, or the ``next_state`` and ``action`` keyword
        parameters): the learner then passes the imagined landing state and the
        action that led there. Without the flag the method sees ``aux`` only and
        the imagined step costs nothing extra.
        """
        ...

    def dynamics_action(
        self, state: Any, actor_output: torch.Tensor, aux: Aux
    ) -> tuple[torch.Tensor, Aux]:
        """Transform an actor output into the dynamics action and controller aux."""
        ...

    def wm_features(
        self,
        state: Any,
        action: torch.Tensor,
        normalized_context: torch.Tensor | None,
        aux: Aux,
    ) -> torch.Tensor:
        """Build the world-model input, including any auxiliary task features."""
        ...

    @property
    def learned_modules(self) -> Mapping[str, nn.Module]:
        """Task modules optimized with the world model and saved in checkpoints."""
        ...

    def extra_updates(self) -> Sequence[Callable[[], Mapping[str, torch.Tensor]]]:
        """Additional updates to run after each policy update."""
        ...

    def observe(
        self,
        state: Any,
        previous_action: torch.Tensor | None,
        context: Any,
        aux: Aux,
    ) -> torch.Tensor:
        """Return one frame of observation for the actor history.

        ``previous_action`` is ``None`` unless ``uses_previous_action``.
        ``context`` is the context ``xi`` (``torch.Tensor``) for a task that has
        one, ``None`` otherwise; a task declares the parameter as it uses it.
        """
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
        """Return the task reward of the imagined step that landed in ``state``.

        ``state`` and ``aux`` are the landing state of the step and its auxiliary
        tensors, ``action`` the action that led there and ``previous_action`` the
        action before it (``None`` unless ``uses_previous_action``).
        """
        ...

    def soft_termination(self, state: Any, aux: Aux) -> torch.Tensor:
        """Return the differentiable termination probability of ``state`` in ``[0, 1]``."""
        ...

    def critic_features(self, state: Any, aux: Aux, normalized_context: Any) -> torch.Tensor:
        """Return the privileged critic input of ``state``.

        ``normalized_context`` is ``normalize_context(xi)`` (``torch.Tensor``)
        for a task that has a context, ``None`` otherwise.
        """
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


class _CodecFeatureWidth:
    """``obs_dim`` of a task that keeps the default ``observe``: its codec's feature width.

    A descriptor rather than a property, so a task may also declare ``obs_dim`` as
    a plain class attribute (as the G1 task does) without conflicting with the base.
    """

    def __get__(self, instance: "MdpBase | None", owner: type | None = None) -> int:
        """The codec's feature width of the instance."""
        del owner
        if instance is None:
            raise AttributeError("obs_dim describes an MDP instance, not the class")
        return instance.codec.feature_dim


class MdpBase:
    """The defaults of every optional MDP member: a task adds ``codec`` and ``reward``.

    The default observation and critic input are the codec's features, there is
    no goal, no context, no auxiliary tensors, no observation noise and no soft
    termination, the actor sees one frame, and every imagination start is valid.
    """

    codec: StateCodec
    """The task's state codec; set by the task (the one member a task cannot default)."""

    obs_dim = _CodecFeatureWidth()
    """The width of :meth:`observe`; a task that keeps the default observation need not set it."""

    uses_previous_action: bool = False
    goal_dim: int = 0
    context_dim: int = 0
    history_length: int = 1
    max_step_reward: float = 1.0
    aux_advance_reads_step: bool = False

    @property
    def aux_schema(self) -> Mapping[str, TensorSpec]:
        """No auxiliary tensors."""
        return {}

    def advance_aux(self, aux: Aux) -> Aux:
        """Nothing to advance."""
        del aux
        return {}

    def dynamics_action(
        self, state: Any, actor_output: torch.Tensor, aux: Aux
    ) -> tuple[torch.Tensor, Aux]:
        """The identity action pipeline, with the auxiliary tensors unchanged."""
        del state
        return actor_output, aux

    def wm_features(
        self,
        state: Any,
        action: torch.Tensor,
        normalized_context: torch.Tensor | None,
        aux: Aux,
    ) -> torch.Tensor:
        """The default ``codec features || action || normalized context`` input."""
        del aux
        features_action = (self.codec.features(state), action)
        if normalized_context is None:
            return torch.cat(features_action, -1)
        return torch.cat((*features_action, normalized_context), -1)

    @property
    def learned_modules(self) -> Mapping[str, nn.Module]:
        """No task-owned learnable modules."""
        return {}

    def extra_updates(self) -> Sequence[Callable[[], Mapping[str, torch.Tensor]]]:
        """No updates beyond the reference learner's policy and critic."""
        return ()

    def observe(
        self,
        state: Any,
        previous_action: torch.Tensor | None,
        context: Any,
        aux: Aux,
    ) -> torch.Tensor:
        """The codec's features of ``state``."""
        del previous_action, context, aux
        return self.codec.features(state)

    def real_observation(
        self,
        state: Any,
        previous_action: torch.Tensor | None,
        context: Any,
        aux: Aux,
    ) -> torch.Tensor:
        """Observe a real state; tasks may add sensor effects absent from imagination."""
        return self.observe(state, previous_action, context, aux)

    def add_noise(self, obs: torch.Tensor) -> torch.Tensor:
        """No sensor noise."""
        return obs

    def goal(self, state: Any, aux: Aux) -> torch.Tensor | None:
        """No goal input."""
        del state, aux
        return None

    def soft_termination(self, state: Any, aux: Aux) -> torch.Tensor:
        """No soft termination."""
        del aux
        return torch.zeros(state_batch_size(state), dtype=torch.float32, device=state_device(state))

    def critic_features(self, state: Any, aux: Aux, normalized_context: Any) -> torch.Tensor:
        """The codec's features of ``state``."""
        del aux, normalized_context
        return self.codec.features(state)

    def normalize_context(self, context: torch.Tensor) -> torch.Tensor:
        """The context as published."""
        return context

    def valid_imagination_start(self, state: Any, aux: Aux, horizon: int) -> torch.Tensor:
        """Every start is valid."""
        del aux, horizon
        return torch.ones(state_batch_size(state), dtype=torch.bool, device=state_device(state))

    def to(self, device: str | torch.device) -> "MdpBase":
        """The MDP itself: it holds no device tensors.

        A task whose MDP owns tensors on the environment device overrides this for
        a learner that runs on another device.
        """
        del device
        return self


def mdp_dynamics_action(
    mdp: SuperMimicMdp, state: Any, actor_output: torch.Tensor, aux: Aux
) -> tuple[torch.Tensor, Aux]:
    """Call the optional action head, or apply its identity default on legacy MDPs."""
    method = getattr(mdp, "dynamics_action", None)
    if method is None:
        return actor_output, aux
    return cast("tuple[torch.Tensor, Aux]", method(state, actor_output, aux))


def mdp_wm_features(
    mdp: SuperMimicMdp,
    state: Any,
    action: torch.Tensor,
    normalized_context: torch.Tensor | None,
    aux: Aux,
) -> torch.Tensor:
    """Call the optional WM input head, or build the original feature concatenation."""
    method = getattr(mdp, "wm_features", None)
    if method is not None:
        return cast("torch.Tensor", method(state, action, normalized_context, aux))
    features_action = (mdp.codec.features(state), action)
    if normalized_context is None:
        return torch.cat(features_action, -1)
    return torch.cat((*features_action, normalized_context), -1)


__all__ = [
    "MdpBase",
    "SuperMimicMdp",
    "mdp_dynamics_action",
    "mdp_wm_features",
]
