"""The contract between a task and the SuperMimic learner.

A task owns three things and injects them into the learner:

* its **state codec** (see :mod:`unisupermimic.contracts.codec`);
* its **MDP**: the differentiable heads evaluated on real and on imagined
  states. A task implements its codec and its ``reward``; every other head has
  a default in :class:`unisupermimic.contracts.mdp.MdpBase` (observation and
  critic input from the codec's features, no goal, no context, no auxiliary
  tensors, no soft termination, one observation frame);
* its **environment**: a UniLab tensor-native env that publishes the learner's
  inputs under two ``info`` keys every step.

The actor (policy network) may be replaced by the task as well; by default the
learner builds :class:`unisupermimic.models.networks.Policy` from the MDP's dimensions.

What the environment publishes
------------------------------
``state.info[STATE_KEY]`` before every step (also from ``init_state()``):
``s`` (the codec's flattened state), the auxiliary tensors of ``mdp.aux_schema``
and, when the MDP has them, ``xi`` (context) and ``a_prev``.
``step().info[TRANSITION_KEY]`` after it: the pre-reset transition ``s``, ``s1``,
``a``, ``r``, ``done`` and the same per-step tensors. ``ep_step`` is optional:
without it the learner counts the steps since the last ``done`` itself. ``term``,
``ep_len`` and ``ep_ret_norm`` are optional logging fields, and any other key is
left alone. Tensors are ``(num_envs, ...)`` on the environment device and the
dictionaries keep their keys.
The package is laid out by concern: :mod:`~unisupermimic.contracts.schema` (the
published records and the task spec), :mod:`~unisupermimic.contracts.codec` and
:mod:`~unisupermimic.contracts.geometry` (the state codec and its math),
:mod:`~unisupermimic.contracts.mdp` (the differentiable heads) and
:mod:`~unisupermimic.contracts.env` (the actor and environment protocols). This
namespace re-exports all of them.
"""

from __future__ import annotations

from unisupermimic.contracts.codec import (
    StateCodec,
    codec_denormalize,
    state_batch_size,
    state_device,
    state_rollout,
    state_slice,
    state_stack,
    state_stack_dim,
)
from unisupermimic.contracts.env import (
    ExamEnv,
    MarginExamEnv,
    SuperMimicActor,
    SuperMimicEnv,
    SuperMimicState,
    get_supermimic_mdp,
)
from unisupermimic.contracts.mdp import (
    MdpBase,
    SuperMimicMdp,
    mdp_dynamics_action,
    mdp_wm_features,
)
from unisupermimic.contracts.schema import (
    EP_STEP_SPEC,
    OPTIONAL_LOGGING_FIELDS,
    OPTIONAL_LOGGING_KEYS,
    RESERVED_FIELDS,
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
    "EP_STEP_SPEC",
    "OPTIONAL_LOGGING_FIELDS",
    "OPTIONAL_LOGGING_KEYS",
    "RESERVED_FIELDS",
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
    "SuperMimicState",
    "TensorSpec",
    "aux_specs",
    "codec_denormalize",
    "frame_fields",
    "get_supermimic_mdp",
    "mdp_dynamics_action",
    "mdp_wm_features",
    "replay_schema",
    "spec_mismatches",
    "state_batch_size",
    "state_device",
    "state_record_schema",
    "state_rollout",
    "state_slice",
    "state_stack",
    "state_stack_dim",
    "task_spec",
    "transition_record_schema",
    "validate_record",
]
