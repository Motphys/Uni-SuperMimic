"""The contract between a task and the SuperMimic learner.

A task owns three things and injects them into the learner:

* its **state codec** (see :mod:`unisupermimic.codec`);
* its **MDP**: the differentiable heads (observation, goal, reward, soft
  termination, critic features) evaluated on real and imagined states;
* its **environment**: a UniLab tensor-native env that publishes the learner's
  inputs under two ``info`` keys every step.

The actor (policy network) may be replaced by the task as well; by default the
learner builds :class:`unisupermimic.networks.Policy` from the MDP's dimensions.

What the environment publishes
------------------------------
``state.info[STATE_KEY]`` before every step (also from ``init_state()``):
``s`` (flattened state), ``xi`` (context), ``ep_step`` (steps since the episode
start, 0 on the first step), ``a_prev`` (when the MDP uses the previous action)
and every auxiliary tensor of ``mdp.aux_schema``. ``step().info[TRANSITION_KEY]``
after it: the pre-reset transition ``s``, ``s1``, ``a``, ``xi``, ``r``, ``done``,
``ep_step`` and the same per-step tensors. ``term``, ``ep_len`` and
``ep_ret_norm`` are optional logging fields. Tensors are ``(num_envs, ...)`` on
the environment device and the dictionaries keep their keys.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, cast, runtime_checkable

import torch
from unilab.base.contracts.env import EnvProtocol

from unisupermimic.codec import StateCodec

STATE_KEY = "supermimic_state"
TRANSITION_KEY = "supermimic"

Aux = dict[str, torch.Tensor]
"""One step's auxiliary tensors, as the environment publishes and the MDP consumes them."""


@dataclass(frozen=True)
class TensorSpec:
    """Shape (without the leading environment dimension) and dtype of a per-step tensor."""

    shape: tuple[int, ...]
    dtype: torch.dtype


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
        """The state codec (see :mod:`unisupermimic.codec`)."""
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


def aux_specs(mdp: SuperMimicMdp) -> dict[str, TensorSpec]:
    """Return the MDP's auxiliary schema as a plain dict in a stable order."""
    return dict(mdp.aux_schema)


def task_spec(mdp: SuperMimicMdp) -> dict[str, Any]:
    """The task-side facts a checkpoint must match to be loaded or evaluated on ``mdp``.

    Covers the codec (its state layout and flag), the actor's input and goal
    dimensions, the history length and the auxiliary schema: everything that
    changes what the saved networks compute, independent of ``SuperMimicConfig``.
    """
    return {
        **mdp.codec.spec(),
        "context_dim": mdp.context_dim,
        "obs_dim": mdp.obs_dim,
        "goal_dim": mdp.goal_dim,
        "history_length": mdp.history_length,
        "uses_previous_action": mdp.uses_previous_action,
        "aux": {
            name: {"shape": list(spec.shape), "dtype": str(spec.dtype)}
            for name, spec in aux_specs(mdp).items()
        },
    }


def spec_mismatches(saved: Any, current: Any, prefix: str = "") -> list[str]:
    """The leaf differences between a saved and the current task spec."""
    if isinstance(saved, dict) and isinstance(current, dict):
        mismatches: list[str] = []
        for key in sorted(set(saved) | set(current)):
            name = f"{prefix}{key}"
            if key not in saved or key not in current:
                mismatches.append(
                    f"{name}: {saved.get(key, '<missing>')} != {current.get(key, '<missing>')}"
                )
            else:
                mismatches += spec_mismatches(saved[key], current[key], f"{name}.")
        return mismatches
    return [] if saved == current else [f"{prefix.rstrip('.')}: {saved!r} != {current!r}"]


def state_record_schema(mdp: SuperMimicMdp) -> dict[str, TensorSpec]:
    """Per-step tensors the environment publishes under ``STATE_KEY`` before a step."""
    action_dim = mdp.codec.action_dim
    schema = {
        "s": TensorSpec((mdp.codec.state_dim,), torch.float32),
        "xi": TensorSpec((mdp.context_dim,), torch.float32),
    }
    if mdp.uses_previous_action:
        schema["a_prev"] = TensorSpec((action_dim,), torch.float32)
    schema.update(aux_specs(mdp))
    schema["ep_step"] = TensorSpec((), torch.int64)
    return schema


def transition_record_schema(mdp: SuperMimicMdp) -> dict[str, TensorSpec]:
    """Per-step tensors the environment publishes under ``TRANSITION_KEY`` after a step."""
    action_dim = mdp.codec.action_dim
    schema = {
        "s": TensorSpec((mdp.codec.state_dim,), torch.float32),
        "s1": TensorSpec((mdp.codec.state_dim,), torch.float32),
        "a": TensorSpec((action_dim,), torch.float32),
    }
    if mdp.uses_previous_action:
        schema["a_prev"] = TensorSpec((action_dim,), torch.float32)
    schema["xi"] = TensorSpec((mdp.context_dim,), torch.float32)
    schema["r"] = TensorSpec((), torch.float32)
    schema.update(aux_specs(mdp))
    schema["ep_step"] = TensorSpec((), torch.int64)
    schema["done"] = TensorSpec((), torch.bool)
    return schema


OPTIONAL_LOGGING_FIELDS = frozenset({"term", "ep_len", "ep_ret_norm"})
"""Optional transition fields: hard terminations and masked episode statistics, used for logging only."""


def replay_schema(mdp: SuperMimicMdp) -> dict[str, TensorSpec]:
    """Per-step tensors the replay buffer stores, with their per-environment shapes."""
    action_dim = mdp.codec.action_dim
    schema = {
        "s": TensorSpec((mdp.codec.state_dim,), torch.float32),
        "s1": TensorSpec((mdp.codec.state_dim,), torch.float32),
        "a": TensorSpec((action_dim,), torch.float32),
    }
    if mdp.uses_previous_action:
        schema["a_prev"] = TensorSpec((action_dim,), torch.float32)
    schema["xi"] = TensorSpec((mdp.context_dim,), torch.float32)
    schema["r"] = TensorSpec((), torch.float32)
    schema.update(aux_specs(mdp))
    schema["ep_step"] = TensorSpec((), torch.int32)
    schema["done"] = TensorSpec((), torch.bool)
    return schema


TRANSITION_ONLY_FIELDS = frozenset({"s1", "a", "r", "done", "ep_step"})
"""Replay fields of a transition that are not part of a frame's state."""


def frame_fields(schema: Mapping[str, TensorSpec]) -> tuple[str, ...]:
    """Return the schema fields that describe one frame (state, context, previous action, auxiliary)."""
    return tuple(name for name in schema if name not in TRANSITION_ONLY_FIELDS)


def _dtype_matches(value: torch.Tensor, dtype: torch.dtype) -> bool:
    """Whether a published tensor has the schema dtype (int32 and int64 are interchangeable)."""
    if value.dtype == dtype:
        return True
    # Integer indices may arrive as int32 or int64; floating tensors must be exact.
    integers = (torch.int32, torch.int64)
    return dtype in integers and value.dtype in integers


def validate_record(record: Mapping[str, Any], schema: Mapping[str, TensorSpec], what: str) -> None:
    """Fail closed unless ``record`` holds exactly ``schema`` with the right shapes and dtypes."""
    missing = sorted(set(schema) - set(record))
    unexpected = sorted(set(record) - set(schema) - OPTIONAL_LOGGING_FIELDS)
    if missing or unexpected:
        raise ValueError(
            f"{what} does not match the SuperMimic contract: missing {missing}, unexpected {unexpected}"
        )
    for name, spec in schema.items():
        value = record[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{what}['{name}'] must be a tensor, got {type(value).__name__}")
        if value.ndim != 1 + len(spec.shape) or tuple(value.shape[1:]) != spec.shape:
            raise ValueError(
                f"{what}['{name}'] must have shape (num_envs, {spec.shape}), got {tuple(value.shape)}"
            )
        if not _dtype_matches(value, spec.dtype):
            raise ValueError(f"{what}['{name}'] must have dtype {spec.dtype}, got {value.dtype}")


__all__ = [
    "OPTIONAL_LOGGING_FIELDS",
    "STATE_KEY",
    "TRANSITION_KEY",
    "TRANSITION_ONLY_FIELDS",
    "Aux",
    "ExamEnv",
    "MarginExamEnv",
    "MdpBase",
    "StateCodec",
    "SuperMimicActor",
    "SuperMimicEnv",
    "SuperMimicMdp",
    "TensorSpec",
    "aux_specs",
    "frame_fields",
    "get_supermimic_mdp",
    "replay_schema",
    "spec_mismatches",
    "state_record_schema",
    "task_spec",
    "transition_record_schema",
    "validate_record",
]
