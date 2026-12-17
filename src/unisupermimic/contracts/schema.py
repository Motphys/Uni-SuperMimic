"""The records a task publishes and the task spec a checkpoint must match.

``TensorSpec`` describes one per-step tensor; ``state_record_schema``,
``transition_record_schema`` and ``replay_schema`` say which tensors the
environment publishes under ``STATE_KEY`` / ``TRANSITION_KEY`` and what the
replay buffer stores; ``validate_record`` fails closed on a mismatch.
``task_spec`` / ``spec_mismatches`` compare the task-side facts a checkpoint
was trained against (see :mod:`unisupermimic.contracts`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from unisupermimic.contracts.mdp import SuperMimicMdp

STATE_KEY = "supermimic_state"
TRANSITION_KEY = "supermimic"

Aux = dict[str, torch.Tensor]
"""One step's auxiliary tensors, as the environment publishes and the MDP consumes them."""


@dataclass(frozen=True)
class TensorSpec:
    """Shape (without the leading environment dimension) and dtype of a per-step tensor."""

    shape: tuple[int, ...]
    dtype: torch.dtype


RESERVED_FIELDS = frozenset({"s", "s1", "a", "r", "done", "xi", "a_prev", "ep_step"})
"""Record fields an auxiliary tensor may not shadow."""

EP_STEP_SPEC = TensorSpec((), torch.int64)
"""The optional episode clock a record may carry: the steps since the episode start."""


def aux_specs(mdp: SuperMimicMdp) -> dict[str, TensorSpec]:
    """Return the MDP's auxiliary schema as a plain dict in a stable order.

    An auxiliary tensor named like a record field would silently replace it in
    the schemas and in the replay buffer, so that fails closed here.
    """
    specs = dict(mdp.aux_schema)
    clash = sorted(set(specs) & (RESERVED_FIELDS | OPTIONAL_LOGGING_FIELDS))
    if clash:
        raise ValueError(f"auxiliary tensors must not shadow record fields: {clash}")
    return specs


def _qualified_name(value: Any) -> str:
    """A stable task-hook name for checkpoint compatibility checks."""
    value_type = value if isinstance(value, type) else type(value)
    return f"{value_type.__module__}.{value_type.__qualname__}"


def task_spec(mdp: SuperMimicMdp, *, actor: Any = None, exploration: Any = None) -> dict[str, Any]:
    """The task-side facts a checkpoint must match to be loaded or evaluated on ``mdp``.

    Covers the codec, actor input, auxiliary schema and every enabled extension
    hook. Default hooks add no keys, keeping checkpoints of the original
    contract compatible with learners that still provide those defaults.
    """
    from unisupermimic.contracts.mdp import MdpBase

    spec = {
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
    if hasattr(mdp.codec, "error_dim"):
        spec["error_dim"] = int(getattr(mdp.codec, "error_dim"))
    hooks: dict[str, Any] = {}
    denormalize = getattr(mdp.codec, "denormalize", None)
    if denormalize is not None:
        hooks["codec_denormalize"] = f"{denormalize.__module__}.{denormalize.__qualname__}"
    for name in ("dynamics_action", "wm_features"):
        method = getattr(mdp, name, None)
        if method is not None and getattr(method, "__func__", None) is not getattr(MdpBase, name):
            hooks[name] = f"{method.__module__}.{method.__qualname__}"
    learned = dict(getattr(mdp, "learned_modules", {}))
    if learned:
        hooks["learned_modules"] = {
            name: _qualified_name(module) for name, module in learned.items()
        }
    extra_hook = getattr(mdp, "extra_updates", None)
    extra_updates = tuple(extra_hook()) if extra_hook is not None else ()
    if extra_updates:
        hooks["extra_updates"] = [
            getattr(update, "__qualname__", _qualified_name(update)) for update in extra_updates
        ]
    if actor is not None and getattr(actor, "uses_aux", False):
        hooks["actor_uses_aux"] = True
    auxiliary_loss = getattr(actor, "auxiliary_loss", None) if actor is not None else None
    if auxiliary_loss is not None:
        hooks["actor_auxiliary_loss"] = f"{auxiliary_loss.__module__}.{auxiliary_loss.__qualname__}"
    if exploration is not None:
        description = {"type": _qualified_name(exploration)}
        for name in ("std", "rho", "uses_aux"):
            if hasattr(exploration, name):
                description[name] = getattr(exploration, name)
        hooks["exploration"] = description
    if hooks:
        spec["hooks"] = hooks
    return spec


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
    schema = {"s": TensorSpec((mdp.codec.state_dim,), torch.float32)}
    if mdp.context_dim:
        schema["xi"] = TensorSpec((mdp.context_dim,), torch.float32)
    if mdp.uses_previous_action:
        schema["a_prev"] = TensorSpec((action_dim,), torch.float32)
    schema.update(aux_specs(mdp))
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
    if mdp.context_dim:
        schema["xi"] = TensorSpec((mdp.context_dim,), torch.float32)
    schema["r"] = TensorSpec((), torch.float32)
    schema.update(aux_specs(mdp))
    schema["done"] = TensorSpec((), torch.bool)
    return schema


OPTIONAL_LOGGING_KEYS = ("ep_len", "ep_ret_norm", "term")
"""The optional transition fields, in the order the learner reads them."""

OPTIONAL_LOGGING_FIELDS = frozenset(OPTIONAL_LOGGING_KEYS)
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
    if mdp.context_dim:
        schema["xi"] = TensorSpec((mdp.context_dim,), torch.float32)
    schema["r"] = TensorSpec((), torch.float32)
    schema.update(aux_specs(mdp))
    # The learner keeps the episode clock itself (from ``done``) unless the
    # environment publishes one; the replay buffer always stores it.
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
    """Fail closed unless every field of ``schema`` is in ``record`` with the right shape and dtype.

    Fields beyond the schema (the optional logging ones, an episode clock, anything
    else the environment publishes) are left alone; an ``ep_step`` that is present
    must be an integer scalar.
    """
    missing = sorted(set(schema) - set(record))
    if missing:
        raise ValueError(f"{what} does not match the SuperMimic contract: missing {missing}")
    if "ep_step" in record:
        schema = {**schema, "ep_step": EP_STEP_SPEC}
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
    "EP_STEP_SPEC",
    "OPTIONAL_LOGGING_FIELDS",
    "OPTIONAL_LOGGING_KEYS",
    "RESERVED_FIELDS",
    "STATE_KEY",
    "TRANSITION_KEY",
    "TRANSITION_ONLY_FIELDS",
    "Aux",
    "TensorSpec",
    "aux_specs",
    "frame_fields",
    "replay_schema",
    "spec_mismatches",
    "state_record_schema",
    "task_spec",
    "transition_record_schema",
    "validate_record",
]
