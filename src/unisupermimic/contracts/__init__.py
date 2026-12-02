"""The contract between a task and the SuperMimic learner.

A task owns three things and injects them into the learner:

* its **state codec** (see :mod:`unisupermimic.contracts.codec`);
* its **MDP**: the differentiable heads (observation, goal, reward, soft
  termination, critic features) evaluated on real and imagined states;
* its **environment**: a UniLab tensor-native env that publishes the learner's
  inputs under two ``info`` keys every step.

The actor (policy network) may be replaced by the task as well; by default the
learner builds :class:`unisupermimic.models.networks.Policy` from the MDP's dimensions.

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
The package is laid out by concern: :mod:`~unisupermimic.contracts.schema` (the
published records and the task spec), :mod:`~unisupermimic.contracts.codec` and
:mod:`~unisupermimic.contracts.geometry` (the state codec and its math),
:mod:`~unisupermimic.contracts.mdp` (the differentiable heads) and
:mod:`~unisupermimic.contracts.env` (the actor and environment protocols). This
namespace re-exports all of them.
"""

from __future__ import annotations

from unisupermimic.contracts.codec import StateCodec
from unisupermimic.contracts.env import (
    ExamEnv,
    MarginExamEnv,
    SuperMimicActor,
    SuperMimicEnv,
    get_supermimic_mdp,
)
from unisupermimic.contracts.mdp import MdpBase, SuperMimicMdp
from unisupermimic.contracts.schema import (
    OPTIONAL_LOGGING_FIELDS,
    STATE_KEY,
    TRANSITION_KEY,
    TRANSITION_ONLY_FIELDS,
    Aux,
    TensorSpec,
    aux_specs,
    frame_fields,
    replay_schema,
    spec_mismatches,
    state_record_schema,
    task_spec,
    transition_record_schema,
    validate_record,
)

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
