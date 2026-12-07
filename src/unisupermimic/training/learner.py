"""The SuperMimic learner: one differentiable world model, imagination, a critic and a policy.

The learner owns the networks, the replay buffer, the updates and the training
loop. Everything task-specific is injected (see :mod:`unisupermimic.contracts`):
the state codec and the differentiable MDP heads, the environment that
publishes transitions, and optionally the actor.
"""

from __future__ import annotations

import copy
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.checkpoint import checkpoint

from unisupermimic.config import RunConfig, SuperMimicConfig
from unisupermimic.contracts import (
    OPTIONAL_LOGGING_KEYS,
    STATE_KEY,
    TRANSITION_KEY,
    Aux,
    ExamEnv,
    MarginExamEnv,
    SuperMimicActor,
    SuperMimicEnv,
    SuperMimicMdp,
    TensorSpec,
    aux_specs,
    get_supermimic_mdp,
    replay_schema,
    spec_mismatches,
    state_record_schema,
    task_spec,
    transition_record_schema,
    validate_record,
)
from unisupermimic.contracts.codec import (
    StateCodec,
    state_batch_size,
    state_detach,
    state_grad,
    state_index,
    state_leaves,
    state_retain_grad,
    state_rollout,
    state_slice,
    state_stack,
    state_stack_dim,
    state_tensors,
)
from unisupermimic.inference import ObservationHistory
from unisupermimic.joint_attention import JointAttentionConfig
from unisupermimic.models.networks import (
    Critic,
    FactoredCritic,
    InverseDynamicsPrior,
    JointTokenPolicy,
    Policy,
    RunningNorm,
    WorldModel,
    run_mlp,
)
from unisupermimic.models.optim import MuonAdam
from unisupermimic.training.fidelity import (
    cap_action_gradients,
    failure_targets,
    priority_probabilities,
    real_value_targets,
    value_quantile_bins,
)
from unisupermimic.training.graphs import (
    CapturedUpdate,
    ReplayGuard,
    capture_stream,
    cumprod_without_host_sync,
    is_rocm,
    over_rocm_node_budget,
    snapshot_tensors,
)
from unisupermimic.training.replay import ReplayBuffer
from unisupermimic.training.sink import IterationReport, LogPeriod, SilentSink, TrainingSink


def _capture_rng_state() -> dict[str, Any]:
    """Snapshot the host and device generators for a resumable checkpoint."""
    # numpy < 2.5 stubs type the no-argument legacy return as a dict; at runtime it is the tuple.
    numpy_state = cast(
        tuple[str, np.typing.NDArray[np.uint32], int, int, float], np.random.get_state()
    )
    return {
        "python": random.getstate(),
        "numpy": [
            numpy_state[0],
            numpy_state[1].tolist(),
            numpy_state[2],
            numpy_state[3],
            numpy_state[4],
        ],
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    """Restore the generators after all checkpoint tensors have been loaded."""
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state(
        (
            numpy_state[0],
            np.asarray(numpy_state[1], dtype=np.uint32),
            numpy_state[2],
            numpy_state[3],
            numpy_state[4],
        )
    )
    torch.set_rng_state(state["torch_cpu"].cpu())
    cuda_state = state["torch_cuda"]
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in cuda_state])


CHECKPOINT_FORMAT = 2
ALGORITHM = "supermimic"

METRIC_NAMES = (
    "wm_loss",
    "wm_err8",
    "pi_loss",
    "v_loss",
    "imag_rew",
    "pi_gradnorm",
    "imag_survival",
)
COLLECT_STAT_NAMES = ("sim_rew", "ep_len", "ep_ret_norm", "term_frac")

# ROCm's flattened small-matrix bmm path is numerically unreliable above a batch
# boundary (~32x4096 rollout); chunk the geometry-heavy reward/critic inputs
# there. Other backends keep a single fused call so their hot path is unchanged.
_SAFE_GEOMETRY_BATCH = 4096 if getattr(torch.version, "hip", None) is not None else 0


_EPISODE_STAT_KEYS = ("ep_len", "ep_ret_norm", "term")
"""The optional transition fields of the episode statistics; each is optional on its own."""


def _empty_stats() -> dict[str, list[torch.Tensor | float]]:
    """New empty lists for the synced collect statistics."""
    return {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": [], "exam_surv": []}


_AGGREGATE_KEYS = ("wm", "wm8", "pi", "v", "ir", "gn", "surv")

F = TypeVar("F", bound=Callable[..., Any])


@dataclass
class _Reads:
    """Host-side copies of one iteration's metrics.

    ``train`` queues the device-to-host copies right after the iteration's train phase was
    issued and before anything else, so they only wait for the work they depend on.
    ``event`` is recorded after the last copy: once it has completed, the pinned buffers hold
    the values. For an iteration that writes a log row, ``aggregate`` holds the period's
    per-iteration metrics including this one (``[key, iteration]``, ``_AGGREGATE_KEYS``
    order) and ``dev_sums`` / ``stats`` the period's collect statistics.
    """

    event: torch.cuda.Event | None
    wm_finite: torch.Tensor
    policy_finite: torch.Tensor
    scalars: torch.Tensor
    aggregate: torch.Tensor | None
    dev_sums: torch.Tensor | None
    # Synced statistics: per key the period's device scalars, or its Python floats.
    stats: dict[str, torch.Tensor | list[float] | None] | None


@dataclass
class _PendingIteration:
    """One iteration of ``train`` whose metrics have not been read on the host yet.

    Its reads are staged (``_Reads``) as soon as its train phase has been issued, so the
    statistics the next collect would move past this iteration are fixed by then. The next
    iteration issues its own collect and train phase before ``train`` waits for them.
    """

    iteration: int
    started: float
    collect_steps: int
    sim_steps: int
    learning_rate: float
    collect_time: float
    learn_time: float
    policy_updated: bool
    exam_fail_ema: float | None
    reads: _Reads
    stats_mark: int


# Slots of the device-side statistics vector (``config.stats_on_device``): running
# float64 sums over the collect steps of the current log period.
_DEV_STAT_FIELDS = (
    "steps",  # collect steps
    "r_sum",  # sum of mean(r) / max_step_reward
    "done_sum",  # sum of sum(done)
    "term_sum",  # sum of sum(term)
    "ep_steps",  # steps with at least one episode end
    "ep_len_sum",  # over those steps: sum of sum(ep_len) / done_count
    "ep_ret_sum",  # over those steps: sum of sum(ep_ret_norm) / done_count
    "exam_steps",  # collect steps taken while exam worlds were active
    "exam_surv_sum",  # over those steps: sum of the exam survival share
)


def _set_requires_grad(module: nn.Module, enabled: bool) -> None:
    """Toggle gradient tracking of every parameter of ``module``."""
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


@dataclass
class _CriticGraph:
    """One captured critic training loop and the static buffers it was captured on."""

    key: tuple[tuple[int, ...], ...]
    graph: "torch.cuda.CUDAGraph"
    input: torch.Tensor
    targets: torch.Tensor
    permutations: torch.Tensor
    loss: torch.Tensor
    # Storages the capture is bound to (critic parameters and buffers, Adam state).
    # A replay is only valid while every one of them is still the same tensor object.
    tensors: list[torch.Tensor]


def _aux_of(record: Mapping[str, torch.Tensor], names: Sequence[str]) -> dict[str, torch.Tensor]:
    """The auxiliary tensors of one record, in schema order."""
    return {name: record[name] for name in names}


def _moved(record: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    """A bridged record: its tensors on the learner device, anything else as published."""
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in record.items()
    }


class SuperMimicLearner:
    """Train a world model, a critic and a policy on the injected environment and MDP.

    ``checkpoint_dir`` is where :meth:`save` writes checkpoints. ``device``
    moves the learner off the environment device (the learner then works on a
    copy of the MDP and bridges tensors at the environment boundary). ``actor``
    replaces the default :class:`~unisupermimic.models.networks.Policy`. ``seed``
    seeds the global torch generators right before the networks are built; the
    learner draws all its random numbers from them, so seed the environment
    before and pass the same ``seed`` here for a reproducible run.
    """

    def __init__(
        self,
        env: SuperMimicEnv,
        config: SuperMimicConfig,
        checkpoint_dir: str | Path,
        *,
        device: str | torch.device | None = None,
        actor: SuperMimicActor | None = None,
        seed: int | None = None,
    ):
        """Validate the settings, seed, build the networks, optimizers, replay and graphs."""
        exam_rows = 0
        if config.exam_frac > 0.0:
            if not isinstance(env, ExamEnv):
                raise TypeError(
                    f"{type(env).__name__} does not support SuperMimic exams "
                    "(missing enable_supermimic_exams)"
                )
            exam_rows = int(round(config.exam_frac * env.num_envs))
            if not 0 < exam_rows < env.num_envs:
                raise ValueError(
                    f"exam_frac {config.exam_frac} resolves to {exam_rows} exam rows of "
                    f"{env.num_envs} environments"
                )
        if config.exam_margin:
            if exam_rows == 0:
                raise ValueError(
                    "SuperMimic exam_margin requires exam_frac > 0: margin mode "
                    "selects the exam worlds' clips"
                )
            if not isinstance(env, MarginExamEnv):
                raise TypeError(
                    f"{type(env).__name__} does not support SuperMimic margin exams "
                    "(missing configure_supermimic_exam_margin)"
                )
            # Configure before any stepping (and any reset-segment capture):
            # the command bakes these Python-level switches into the captured
            # segment's branch layout once, here.
            env.configure_supermimic_exam_margin(
                frontier_frac=config.frontier_frac, fail_ema=config.fail_ema
            )
        self._exam_rows_planned = exam_rows
        # Margin mode re-selects the exam clips at iteration boundaries.
        self._margin_exam_env: MarginExamEnv | None = (
            cast(MarginExamEnv, env) if config.exam_margin else None
        )

        if seed is not None:
            torch.manual_seed(seed)
        if actor is not None and not isinstance(actor, SuperMimicActor):
            raise TypeError(
                f"{type(actor).__name__} does not provide the SuperMimic actor contract"
            )
        self.env = env
        self.config = config
        if config.sobolev_weight:
            import torch._functorch.config as functorch_config

            functorch_config.donated_buffer = False
        self.checkpoint_dir = Path(checkpoint_dir)
        self.env_device = torch.device(env.device)
        self.device = self.env_device if device is None else torch.device(device)
        # HOST_BRIDGE backends (e.g. MuJoCo) keep env tensors on CPU while the
        # learner may run on an accelerator (MPS on macOS); when the two differ,
        # the learner works on its own MDP copy and bridges tensors at the env
        # boundary. On CUDA/ROCm the devices always match and nothing changes.
        self._bridged = self.device != self.env_device
        # Explicit CUDA graphs need a CUDA device; on ROCm they run with the runtime
        # workarounds of ``unisupermimic.training.graphs``. The launch-overhead switches
        # default to ``None`` / ``"auto"`` and follow this; an explicit request on any other
        # device is a configuration error.
        self._cuda_graphs: bool = self.device.type == "cuda"
        self._fidelity_policy = any(
            (
                config.activation_checkpointing,
                config.median_grad_cap > 0.0,
                config.prioritized_starts,
                config.sobolev_weight > 0.0,
            )
        )
        self._fidelity_critic = any(
            (
                config.factored_critic,
                config.critic_replay_slots > 1,
                config.critic_target_tau > 0.0,
                config.failure_weight > 0.0,
                config.real_value_weight > 0.0,
                config.sobolev_weight > 0.0,
            )
        )
        if self._fidelity_policy and config.policy_graph:
            raise ValueError("first-order policy options require policy_graph=false")
        if self._fidelity_critic and config.critic_update == "graph":
            raise ValueError("first-order critic options require critic_update=eager")

        def follow_device(requested: bool | None, name: str) -> bool:
            """Resolve a tri-state graph switch against the device."""
            if requested is None:
                return self._cuda_graphs
            if requested and not self._cuda_graphs:
                raise ValueError(
                    f"SuperMimicConfig.{name}=True requires a CUDA-graph capable device "
                    f"(NVIDIA CUDA or ROCm), got {self.device}"
                )
            return requested

        if config.critic_update == "graph" and not self._cuda_graphs:
            raise ValueError(
                "SuperMimicConfig.critic_update='graph' requires a CUDA device "
                "(NVIDIA CUDA or ROCm), "
                f"got {self.device}"
            )
        self._wm_graph_enabled = follow_device(config.wm_graph, "wm_graph")
        self._pi_graph_enabled = (
            follow_device(config.policy_graph, "policy_graph") and not self._fidelity_policy
        )
        self._opt_graph_enabled = follow_device(config.optimizer_graph, "optimizer_graph")
        if config.optimizer_graph and (
            config.wm_opt != "muon"
            or config.pi_opt != "muon"
            or not self._wm_graph_enabled
            or not self._pi_graph_enabled
            or not config.no_sync
        ):
            raise ValueError(
                "SuperMimicConfig.optimizer_graph=True requires wm_opt='muon' and "
                "pi_opt='muon', wm_graph and policy_graph on a CUDA device, and no_sync"
            )
        self._wm_step_graph_enabled = (
            self._opt_graph_enabled and self._wm_graph_enabled and config.wm_opt == "muon"
        )
        self._pi_step_graph_enabled = (
            self._opt_graph_enabled
            and self._pi_graph_enabled
            and config.pi_opt == "muon"
            and config.no_sync
        )
        # The device-side statistics run on any device (host bridges move the transition to
        # the learner device first); ``auto`` follows the CUDA graphs, since the per-step sync
        # they remove is what stalls the host on a GPU fast enough to matter.
        self._stats_on_device = (
            self._cuda_graphs if config.stats_on_device is None else config.stats_on_device
        )
        self._collect_graph_enabled = follow_device(config.collect_graph, "collect_graph")
        if config.collect_graph and (
            self._bridged or not config.no_sync or not self._stats_on_device
        ):
            raise ValueError(
                "SuperMimicConfig.collect_graph=True requires the env on the learner's CUDA "
                "device (NVIDIA CUDA or ROCm), no_sync and the device-side statistics "
                "(stats_on_device)"
            )
        if config.inductor_cpp_wrapper and self.device.type != "cuda":
            raise ValueError(
                f"SuperMimicConfig.inductor_cpp_wrapper=True requires a CUDA device, "
                f"got {self.device}"
            )
        if config.inductor_cpp_wrapper:
            # Process-wide inductor switch; it has to be set before the first compile.
            import torch._inductor.config as inductor_config

            inductor_config.cpp_wrapper = True
        mdp = get_supermimic_mdp(env)
        self.mdp: SuperMimicMdp = mdp.to(self.device) if self._bridged else mdp
        self.codec: StateCodec = self.mdp.codec
        self._aux_names = tuple(aux_specs(self.mdp))
        self._has_context = self.mdp.context_dim > 0
        self._state_schema = state_record_schema(self.mdp)
        self._transition_schema = transition_record_schema(self.mdp)
        # What the post-step work reads. The required transition fields are known
        # here; the optional logging fields a transition carries join per step
        # (``_post_step_optional``), so the post-step graph is recorded with
        # exactly those of the steps it replays.
        self._post_step_fixed = (
            "s",
            "s1",
            "a",
            *(("xi",) if self._has_context else ()),
            "r",
            *self._aux_names,
        )
        self._post_step_optional: tuple[str, ...] | None = None
        self._post_step_keys = (*self._post_step_fixed, "done")
        # Whether the task's ``advance_aux`` reads the imagined step, and the
        # learner's own episode clock (``None`` while the environment publishes one).
        self._aux_step = bool(getattr(self.mdp, "aux_advance_reads_step", False))
        self._ep_step: torch.Tensor | None = None
        self._transition_checked = False

        self.wm = WorldModel(
            self.codec,
            self.mdp.context_dim,
            config.wm_hidden,
            amp_dtype=config.amp_dtype,
            no_sync=config.no_sync,
        ).to(self.device)
        if actor is None and isinstance(config, JointAttentionConfig):
            goal_frames = getattr(self.mdp, "goal_frames", None)
            if goal_frames is None:
                raise ValueError("JointTokenPolicy needs a task MDP with goal_frames")
            actor = JointTokenPolicy(
                self.mdp.obs_dim,
                self.mdp.goal_dim,
                goal_frames=goal_frames,
                hist=self.mdp.history_length,
                num_joints=self.codec.action_dim,
                dim=config.joint_dim,
                heads=config.joint_heads,
                ff_dim=config.joint_ff_dim,
                amp_dtype=config.amp_dtype,
                no_sync=config.no_sync,
            )
        if actor is None:
            actor = Policy(
                self.mdp.obs_dim,
                self.mdp.goal_dim,
                self.codec.action_dim,
                hist=self.mdp.history_length,
                z_dim=config.z_dim,
                hidden=config.policy_hidden,
                amp_dtype=config.amp_dtype,
                no_sync=config.no_sync,
            )
        # The same object seen two ways: the contract the learner calls, and the module
        # whose parameters, buffers and state it trains, snapshots and checkpoints.
        self.actor: SuperMimicActor = actor
        self.actor_module = cast(nn.Module, actor).to(self.device)
        # An actor with input normalizers defines ``update_normalizers``; bound once.
        self._update_actor_normalizers = getattr(self.actor, "update_normalizers", None)
        critic_class = FactoredCritic if config.factored_critic else Critic
        self.critic = critic_class(
            self._critic_input_dim(),
            config.critic_hidden,
            amp_dtype=config.amp_dtype,
            no_sync=config.no_sync,
        ).to(self.device)
        if isinstance(self.critic, FactoredCritic):
            self.critic.max_value = self.mdp.max_step_reward / (1.0 - config.gamma)
        self.target_critic = (
            copy.deepcopy(self.critic).requires_grad_(False)
            if config.critic_target_tau > 0.0
            else None
        )
        initial_info = self._state_info()
        validate_record(initial_info, self._state_schema, f"state.info['{STATE_KEY}']")
        # The episode clock is the environment's when its records carry ``ep_step``,
        # else the learner counts the steps since each row's last ``done`` (an
        # environment that resets rows without a ``done`` publishes ``ep_step``).
        # Records may carry more than the schema; only the schema's fields (and the
        # clock) reach the captured step, each as a tensor copy.
        self._env_ep_step = "ep_step" in initial_info
        self._state_keys = (*self._state_schema, *(("ep_step",) if self._env_ep_step else ()))
        self._project_state = set(initial_info) != set(self._state_keys)
        self._ep_step = (
            None
            if self._env_ep_step
            else torch.zeros(env.num_envs, dtype=torch.int64, device=self.device)
        )
        self.pi_avg = None
        # Calls made so far to ``_update_ema``; torch's own counter lives on the device and
        # reading it would synchronize (see ``_update_ema``).
        self._ema_updates = 0
        if config.pi_ema > 0:
            # Polyak average of the policy weights; checkpoints and evaluation use it while the
            # raw ``self.actor`` keeps being trained. Buffers (running normalizers) are averaged too.
            self.pi_avg = AveragedModel(
                self.actor_module,
                multi_avg_fn=get_ema_multi_avg_fn(config.pi_ema),
                use_buffers=True,
            )
        fused_adam = self.device.type == "cuda"
        if config.wm_opt == "muon":
            self.opt_wm = MuonAdam(
                self.wm,
                self.wm.muon_modules,
                lr=config.lr,
                betas=(0.9, 0.999),
                fused=fused_adam,
                capturable=self._wm_step_graph_enabled,
            )
        else:
            self.opt_wm = torch.optim.Adam(self.wm.parameters(), lr=config.lr, fused=fused_adam)
        if config.pi_opt == "muon":
            self.opt_pi = MuonAdam(
                self.actor_module,
                # An actor declares its Muon scope through ``muon_modules``; the default
                # is the whole module.
                cast(
                    Sequence[nn.Module],
                    getattr(actor, "muon_modules", (self.actor_module,)),
                ),
                lr=config.lr,
                betas=(0.9, 0.95),
                muon_parameters=actor.muon_parameters()
                if isinstance(actor, JointTokenPolicy)
                else None,
                fused=fused_adam,
                capturable=self._pi_step_graph_enabled,
            )
        else:
            self.opt_pi = torch.optim.Adam(
                self.actor_module.parameters(), lr=config.lr, betas=(0.9, 0.95), fused=fused_adam
            )
        self._critic_params = list(self.critic.parameters())
        self._critic_buffers = list(self.critic.buffers())
        # Anywhere but a CUDA device ``auto`` / ``graph`` resolve to the eager loop (``graph``
        # off CUDA is rejected above), so the training semantics are the same on every device.
        self._critic_graph_enabled = (
            config.critic_update in ("auto", "graph")
            and not config.no_critic
            and not self._fidelity_critic
            and self._cuda_graphs
        )
        self._critic_graph_state: _CriticGraph | None = None
        self._critic_replay = ReplayGuard()
        # The captured critic loop was over ROCm's node budget: it runs eagerly from now on.
        self._critic_graph_refused = False
        if self._critic_graph_enabled:
            # A captured graph freezes every Python float it reads, but ``train()`` re-binds
            # a float lr on the param group each iteration (cosine decay). The capturable
            # fused Adam takes the learning rate from a device tensor instead, which
            # ``_sync_critic_lr`` refreshes between replays. It is the same fused kernel, so
            # the updates stay bit-identical to the float-lr path.
            self._v_lr = torch.tensor(config.lr, dtype=torch.float32, device=self.device)
            self.opt_v = torch.optim.Adam(
                self._critic_params, lr=self._v_lr, fused=True, capturable=True
            )
        else:
            self.opt_v = torch.optim.Adam(self.critic.parameters(), lr=config.lr, fused=fused_adam)
        self._v_mean = torch.zeros((), device=self.device)
        self._v_std = torch.ones((), device=self.device)
        self._v_ema = 0.01
        self._v_init = False
        self._state_norm = RunningNorm(self.codec.state_dim, no_sync=config.no_sync).to(self.device)
        self._critic_fifo: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._priority_gradient_ema = torch.ones(config.priority_bins, device=self.device)
        self._priority_updates = 0
        self._rollout_action_grad_sq: torch.Tensor | None = None
        self._last_wm_window: dict[str, torch.Tensor] | None = None
        self.idm: InverseDynamicsPrior | None = None
        self.opt_idm: torch.optim.Optimizer | None = None
        self._idm_loss = torch.zeros((), device=self.device)
        if config.idm_prior:
            idm_input = getattr(self.mdp, "idm_input", None)
            idm_action = getattr(self.mdp, "idm_kinematic_action", None)
            if idm_input is None or idm_action is None:
                raise TypeError("idm_prior requires MDP.idm_input and idm_kinematic_action")
            with torch.no_grad():
                context = initial_info.get("xi")
                if context is None:
                    raise ValueError("idm_prior requires a context-bearing task")
                sample = idm_input(
                    self.codec.unflatten(initial_info["s"]),
                    _aux_of(initial_info, self._aux_names),
                    context,
                    self.mdp.normalize_context(context),
                )
            self.idm = InverseDynamicsPrior(
                int(sample.shape[-1]), self.codec.action_dim, no_sync=config.no_sync
            ).to(self.device)
            self.opt_idm = torch.optim.Adam(
                self.idm.parameters(), lr=config.idm_lr, fused=fused_adam
            )

        self.buffer = ReplayBuffer(
            config.buffer_steps, env.num_envs, self.device, replay_schema(self.mdp)
        )
        self.history = ObservationHistory(
            env.num_envs, self.mdp.history_length, self.mdp.obs_dim, self.device
        )
        self.obs_hist = self.history.values
        self.err_floor = self.codec.error_floor.to(self.device)

        self.iteration = 0
        self.sim_steps = 0
        self.wall_time = 0.0
        # Exam schedule (all zeros while exams are off or not yet started):
        # ``_exam_rows`` counts the active exam worlds (the last rows), and
        # ``_exam_share`` is the probability each imagination start is drawn
        # from those rows' transitions. ``_exam_fail_ema`` carries the mean
        # failure EMA of the currently examined clips (margin mode only).
        self._exam_rows = 0
        self._exam_share = 0.0
        self._exam_fail_ema: float | None = None
        self.stats = _empty_stats()
        # Device-side collect statistics (``stats_on_device``), see ``_accumulate_stats``.
        self._dev_stats = None
        self._dev_unit = None
        if self._stats_on_device:
            self._dev_stats = torch.zeros(
                len(_DEV_STAT_FIELDS), dtype=torch.float64, device=self.device
            )
            # Scalar constants (one, zero) for the per-step row, without a host->device copy.
            self._dev_unit = torch.tensor([1.0, 0.0], dtype=torch.float64, device=self.device)
        self._wm_rollout_fn = self._compile(self._wm_rollout)
        self._wm_err_fn = self._compile(self._wm_err)
        self._imag_step_fn = (
            self._imag_step if config.activation_checkpointing else self._compile(self._imag_step)
        )
        self._reward_term_fn = self._compile(self._reward_term)
        self._critic_input_fn = (
            self._critic_input if config.sobolev_weight else self._compile(self._critic_input)
        )
        # Compiled like the update helpers: unflattening the sampled states is a few
        # dozen eager launches per iteration (the rotation conversion), one fused kernel
        # here.
        self._start_valid_fn = self._compile(self._start_valid)
        # Explicit CUDA graphs over the gradient steps. The policy graph clones the outputs
        # the training loop keeps past the next replay.
        self._wm_graph = CapturedUpdate() if self._wm_graph_enabled else None
        self._pi_graph = CapturedUpdate(clone_outputs=(0, 4, 7)) if self._pi_graph_enabled else None
        # ... and over the optimizer steps that follow them. Both graphs warm up for the
        # same number of calls and the gradient step precedes its optimizer step, so by the
        # time a step graph is recorded the gradient graph is already replaying and the
        # gradients sit at the address they keep from then on.
        self._wm_step_graph = (
            CapturedUpdate(
                snapshot=partial(self._snapshot_step, [self.wm], cast(MuonAdam, self.opt_wm))
            )
            if self._wm_step_graph_enabled
            else None
        )
        self._pi_step_graph = (
            CapturedUpdate(
                clone_outputs=(0,),
                snapshot=partial(
                    self._snapshot_step,
                    [self.actor_module] + ([self.pi_avg.module] if self.pi_avg is not None else []),
                    cast(MuonAdam, self.opt_pi),
                ),
            )
            if self._pi_step_graph_enabled
            else None
        )

        # The learner's own work around each env step. Both bodies advance normalizers
        # (and the first one the observation history) in place, which the capture's
        # warm-ups do for real three times: the snapshots put that back.
        self._collect_act_graph = (
            CapturedUpdate(
                snapshot=partial(snapshot_tensors, [self.obs_hist, *self.actor_module.buffers()])
            )
            if self._collect_graph_enabled and not self._bridged and config.no_sync
            else None
        )
        self._collect_post_graph = None
        if (
            self._collect_graph_enabled
            and not self._bridged
            and config.no_sync
            and self._stats_on_device
        ):
            assert self._dev_stats is not None  # created with the device-side statistics
            self._collect_post_graph = CapturedUpdate(
                snapshot=partial(snapshot_tensors, [*self.wm.buffers(), self._dev_stats])
            )

    def close(self) -> None:
        """Release the CUDA graphs now.

        The learner's graphs hold bound methods of the learner, so a dropped
        learner is only reclaimed by the cyclic garbage collector, at an
        arbitrary later time. Reclaiming a CUDA graph while another capture is
        running corrupts the CUDA context, so call this before dropping a
        learner in a process that keeps capturing graphs (several learners in a
        row, tests).
        """
        graphs = (
            self._wm_graph,
            self._pi_graph,
            self._wm_step_graph,
            self._pi_step_graph,
            self._collect_act_graph,
            self._collect_post_graph,
        )
        for graph in graphs:
            if graph is not None:
                graph.reset()
        if self._critic_graph_state is not None:
            self._critic_graph_state.graph.reset()
            self._critic_graph_state = None
        self._critic_graph_refused = False
        self._critic_replay.reset()

    def _compile(self, function: F) -> F:
        """``torch.compile`` a helper unless compilation is off (AOT-only on MPS)."""
        if not self.config.compile:
            return function
        if self.device.type == "mps":
            # Inductor Metal codegen is not usable on MPS; keep AOT graph
            # capture without kernel generation.
            return cast(F, torch.compile(function, backend="aot_eager"))
        return cast(F, torch.compile(function))

    def _state_info(self) -> dict[str, torch.Tensor]:
        """The environment's current-state record, moved to the learner device when bridged."""
        state = self.env.state
        if state is None:
            state = self.env.init_state()
            if self._ep_step is not None:
                self._ep_step.zero_()
        info: dict[str, torch.Tensor] = state.info[STATE_KEY]
        if self._bridged:
            info = _moved(info, self.device)
        return info

    def _critic_input_dim(self) -> int:
        """The width of the task's critic features."""
        info = self._state_info()
        with torch.no_grad():
            features = self.mdp.critic_features(
                self.codec.unflatten(info["s"]),
                _aux_of(info, self._aux_names),
                self.mdp.normalize_context(info["xi"]) if self._has_context else None,
            )
        return int(features.shape[-1])

    def _wm_rollout(
        self, states: torch.Tensor, actions: torch.Tensor, contexts: torch.Tensor | None
    ) -> Any:
        """Roll the world model ``wm_window`` open-loop steps from each window start.

        The predictions are stacked along a new window axis (dimension 1), in
        whatever layout the codec's state has.
        """
        state = self.codec.unflatten(states[:, 0])
        predictions = []
        for index in range(self.config.wm_window):
            normalized = (
                None if contexts is None else self.mdp.normalize_context(contexts[:, index])
            )
            state = self.wm.step(state, actions[:, index], normalized)
            predictions.append(state)
        return state_stack_dim(predictions, 1)

    def _wm_err(
        self, predicted: tuple[torch.Tensor, ...], next_states: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The window loss, last-step error, and per-trajectory eight-frame error."""
        std = torch.maximum(self.wm.inc_norm.std(), self.err_floor)
        error = (self.codec.error(predicted, self.codec.unflatten(next_states)) / std) ** 2
        error = error.mean(-1)
        trajectory = (error * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return (error * mask).sum() / next_states.shape[0], error[:, -1], trajectory

    def _accumulate_action_gradient(self, gradient: torch.Tensor) -> None:
        """Collect uncapped per-row action-gradient norms for prioritized starts."""
        if self._rollout_action_grad_sq is not None:
            self._rollout_action_grad_sq.add_(gradient.detach().square().sum(dim=-1))

    def _imag_step(
        self,
        state: Any,
        obs_hist: torch.Tensor,
        previous_action: torch.Tensor | None,
        context: torch.Tensor | None,
        aux: Aux,
        normalized_context: torch.Tensor | None,
        goal: torch.Tensor | None,
    ) -> tuple[Any, torch.Tensor | None, torch.Tensor, Aux, torch.Tensor | None]:
        """One imagined step: act, roll the world model, observe, shift the history.

        A task whose ``advance_aux`` reads the imagined step receives the landing
        state and the action that led there.
        """
        if self.config.activation_checkpointing and torch.is_grad_enabled():
            action = checkpoint(
                self.actor,
                obs_hist,
                goal,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            action = self.actor(obs_hist, goal)
        action = cap_action_gradients(cast(torch.Tensor, action), self.config.median_grad_cap)
        if self.config.prioritized_starts and action.requires_grad:
            action.register_hook(self._accumulate_action_gradient)
        next_state = self.wm.step(state, cast(torch.Tensor, action), normalized_context)
        if self._aux_step:
            advance = cast("Callable[..., Aux]", self.mdp.advance_aux)
            next_aux = advance(aux, next_state=next_state, action=cast(torch.Tensor, action))
        else:
            next_aux = self.mdp.advance_aux(aux)
        # A task that ignores the previous action sees ``None`` here, as in ``collect``.
        previous = action if self.mdp.uses_previous_action else None
        obs = self.mdp.add_noise(self.mdp.observe(next_state, previous, context, next_aux))
        next_hist = torch.cat((obs_hist[:, 1:], obs.unsqueeze(1)), 1)
        next_goal = self.mdp.goal(next_state, next_aux)
        return next_state, action, next_hist, next_aux, next_goal

    def _reward_term(
        self,
        state: Any,
        aux: Aux,
        action: torch.Tensor,
        previous_action: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The task reward and soft termination of one imagined state."""
        return self.mdp.reward(state, aux, action, previous_action), self.mdp.soft_termination(
            state, aux
        )

    def _critic_input(
        self,
        state: Any,
        aux: Aux,
        normalized_context: torch.Tensor | None,
    ) -> torch.Tensor:
        """The task's critic features of one imagined state."""
        return self.mdp.critic_features(state, aux, normalized_context)

    def _batched_reward_term(
        self,
        state: Any,
        aux: Aux,
        action: torch.Tensor,
        previous_action: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``_reward_term`` in ROCm-safe chunks, otherwise in one call."""
        size = next(iter(aux.values())).shape[0] if aux else state_batch_size(state)
        chunk_size = (
            getattr(getattr(self, "config", None), "geometry_batch", 0) or _SAFE_GEOMETRY_BATCH
        )
        if not chunk_size or size <= chunk_size:
            return self._reward_term_fn(state, aux, action, previous_action)
        reward_parts, done_parts = [], []
        for start in range(0, size, chunk_size):
            stop = start + chunk_size
            reward, done = self._reward_term_fn(
                state_slice(state, start, stop),
                {name: value[start:stop] for name, value in aux.items()},
                action[start:stop],
                None if previous_action is None else previous_action[start:stop],
            )
            reward_parts.append(reward)
            done_parts.append(done)
        return torch.cat(reward_parts), torch.cat(done_parts)

    def _batched_critic_input(
        self,
        state: Any,
        aux: Aux,
        normalized_context: torch.Tensor | None,
    ) -> torch.Tensor:
        """``_critic_input`` in ROCm-safe chunks, otherwise in one call."""
        size = next(iter(aux.values())).shape[0] if aux else state_batch_size(state)
        chunk_size = (
            getattr(getattr(self, "config", None), "geometry_batch", 0) or _SAFE_GEOMETRY_BATCH
        )
        if not chunk_size or size <= chunk_size:
            return self._critic_input_fn(state, aux, normalized_context)
        parts = []
        for start in range(0, size, chunk_size):
            stop = start + chunk_size
            parts.append(
                self._critic_input_fn(
                    state_slice(state, start, stop),
                    {name: value[start:stop] for name, value in aux.items()},
                    None if normalized_context is None else normalized_context[start:stop],
                )
            )
        return torch.cat(parts)

    @torch.no_grad()
    def collect(self, n_steps: int) -> None:
        """Collect ``n_steps`` environment steps into the replay buffer."""
        for _ in range(n_steps):
            info = self._state_info()
            if self._project_state or len(info) != len(self._state_keys):
                # More than the schema's fields (and the clock): keep those, so the
                # captured step sees the same keys on every step.
                info = {key: info[key] for key in self._state_keys}
            act_graph = self._collect_act_graph
            if act_graph is None:
                (action,) = self._act_body(info)
            else:
                (action,) = act_graph.step(self._act_body, info)
            if self._bridged:
                step_state = self.env.step(action.to(self.env_device))
            else:
                step_state = self.env.step(action)
            transition = step_state.info[TRANSITION_KEY]
            if self._bridged:
                transition = _moved(transition, self.device)
            if not self._transition_checked:
                validate_record(
                    transition, self._transition_schema, f"step().info['{TRANSITION_KEY}']"
                )
                self._transition_checked = True
            post_graph = self._collect_post_graph
            seen = self._post_step_optional or ()
            optional = tuple(
                key for key in OPTIONAL_LOGGING_KEYS if key in transition or key in seen
            )
            if optional != seen:
                # The first transition, or one with an optional logging field not seen
                # before: the post-step graph is recorded with every such field the
                # environment publishes, and a new one re-records it. A step without
                # one of them takes the eager path below.
                self._post_step_optional = optional
                self._post_step_keys = (
                    *self._post_step_fixed,
                    *(key for key in ("ep_len", "ep_ret_norm") if key in optional),
                    "done",
                    *(("term",) if "term" in optional else ()),
                )
                if post_graph is not None:
                    post_graph.reset()
            # The replay buffer always stores an episode clock: the transition's own,
            # else the one of the state it started from, else the learner's count (the
            # count of the step that led to the transition; it restarts on the rows
            # that ended).
            if "ep_step" in transition:
                stored = transition
            else:
                clock = info["ep_step"] if "ep_step" in info else self._ep_step
                stored = {**transition, "ep_step": clock}
            if "truncated" not in stored:
                hard = transition.get("term", torch.zeros_like(transition["done"]))
                stored = {**stored, "truncated": transition["done"] & ~hard}
            self.buffer.add(stored)
            if self._ep_step is not None:
                self._ep_step.copy_(torch.where(transition["done"], 0, self._ep_step + 1))
            if post_graph is not None and all(key in transition for key in self._post_step_keys):
                post_graph.step(
                    self._post_step_body, {key: transition[key] for key in self._post_step_keys}
                )
            else:
                self._post_step(transition)
            self.sim_steps += self.env.num_envs

    def _act_body(self, info: dict[str, torch.Tensor]) -> tuple[torch.Tensor]:
        """The learner's work before an env step: observation, goal, policy, action.

        The eager step of ``collect`` and the body its ``collect_graph`` records, so the
        history is refreshed in place rather than re-bound. Exam worlds (when active) act
        with the deployed (EMA) policy, as the evaluation would; their transitions still
        feed the replay buffer and the world-model normalizers.
        """
        state = self.codec.unflatten(info["s"])
        aux = _aux_of(info, self._aux_names)
        obs = self.mdp.add_noise(self.mdp.observe(state, info.get("a_prev"), info.get("xi"), aux))
        fresh = info["ep_step"] == 0 if self._env_ep_step else self._ep_step == 0
        self.history.push_(obs, fresh)
        goal = self.mdp.goal(state, aux)
        if self._update_actor_normalizers is not None:
            self._update_actor_normalizers(obs, goal)
        action = self.actor(self.obs_hist, goal)
        if self.idm is not None and self.iteration < self.config.idm_steps:
            context = info.get("xi")
            assert context is not None
            normalized = self.mdp.normalize_context(context)
            residual_input = cast(Any, self.mdp).idm_input(state, aux, context, normalized)
            self.idm.update_normalizer(residual_input)
            prior = cast(Any, self.mdp).idm_kinematic_action(state, aux, context) + self.idm(
                residual_input
            )
            progress = self.iteration / self.config.idm_steps
            alpha = 0.5 * (1.0 + math.cos(math.pi * progress))
            action = action + alpha * prior.detach()
        clip = self.config.action_clip
        if clip is not None:
            action = torch.clamp(action, -clip, clip)
        if self.config.action_noise_std > 0.0:
            noise = self.config.action_noise_std * torch.randn_like(action)
            action = action + noise if clip is None else torch.clamp(action + noise, -clip, clip)
        if self._exam_rows:
            assert self.pi_avg is not None
            exam_goal = None if goal is None else goal[-self._exam_rows :]
            exam_action = self.pi_avg.module(self.obs_hist[-self._exam_rows :], exam_goal)
            override = exam_action if clip is None else torch.clamp(exam_action, -clip, clip)
            action[-self._exam_rows :] = override.to(action.dtype)
        return (action,)

    def _post_step(self, transition: dict[str, torch.Tensor]) -> None:
        """The learner's work after an env step: world-model normalizers, then statistics."""
        initial = self.codec.unflatten(transition["s"])
        next_state = self.codec.unflatten(transition["s1"])
        context = self.mdp.normalize_context(transition["xi"]) if self._has_context else None
        self.wm.in_norm.update(self.wm.inputs(initial, transition["a"], context))
        self.wm.out_norm.update(self.codec.targets(initial, next_state))
        self.wm.inc_norm.update(self.codec.increments(initial, next_state))
        if self.config.sobolev_weight:
            self._state_norm.update(transition["s"])
        if self._dev_stats is not None:
            # The same statistics as the appends below, accumulated on the device: no
            # ``float()`` and no host branch, so the host runs on without waiting for the
            # env pipeline to drain.
            self._accumulate_stats(transition)
            return
        self.stats["r"].append(transition["r"].mean() / self.mdp.max_step_reward)
        if self._exam_rows:
            # Per-step survival of the exam worlds: the share whose danger
            # probability stays under the termination band. These episodes
            # never hard-terminate, so this is the observable for whether
            # the exams are improving.
            rows = slice(self.env.num_envs - self._exam_rows, None)
            landing = self.codec.unflatten(transition["s1"][rows])
            danger = self.mdp.soft_termination(
                landing, self._exam_next_aux(transition, rows, landing)
            )
            self.stats["exam_surv"].append((danger < 0.5).float().mean())
        if any(key in transition for key in _EPISODE_STAT_KEYS):
            # Episode statistics are full-width and masked (non-done rows
            # carry zero), so aggregate with the done count. Exam episodes
            # stay out of them: their only end is the clip end. Each of the
            # three fields is optional on its own.
            done = transition["done"]
            term = transition.get("term")
            if term is None:
                term = torch.zeros_like(done)
            if self._exam_rows:
                done = done[: self.env.num_envs - self._exam_rows]
                term = term[: self.env.num_envs - self._exam_rows]
            done_count = float(done.sum())
            if done_count > 0.0:
                if "ep_len" in transition:
                    self.stats["ep_len"].append(float(transition["ep_len"].sum()) / done_count)
                if "ep_ret_norm" in transition:
                    self.stats["ep_ret"].append(float(transition["ep_ret_norm"].sum()) / done_count)
            self.stats["term"].append(term.float().sum())
            self.stats["done"].append(done.float().sum())

    def _exam_next_aux(
        self, transition: dict[str, torch.Tensor], rows: slice, landing: Any
    ) -> dict[str, torch.Tensor]:
        """The exam rows' auxiliary tensors one step after the transition.

        ``landing`` is the unflattened ``s1`` of those rows; a task whose
        ``advance_aux`` reads the imagined step gets it and the action, the others
        pay for neither.
        """
        aux = {name: transition[name][rows] for name in self._aux_names}
        if not self._aux_step:
            return dict(self.mdp.advance_aux(aux))
        advance = cast("Callable[..., Aux]", self.mdp.advance_aux)
        return dict(advance(aux, next_state=landing, action=transition["a"][rows]))

    def _post_step_body(self, inputs: dict[str, torch.Tensor]) -> tuple:
        # The ``collect_graph`` body: ``_post_step`` on the device-side statistics path
        # (the synced appends of the other path are host work by construction).
        """The post-step graph body: ``_post_step`` on the device-side statistics path."""
        self._post_step(inputs)
        return ()

    def _wm_loss_grads(
        self, window: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward, loss and backward of one window (eager and graph-replayed alike)."""
        predicted = self._wm_rollout_fn(window["s"], window["a"], window.get("xi"))
        loss, last_error, trajectory_error = self._wm_err_fn(
            predicted, window["s1"], window["mask"]
        )
        self.opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        return loss, last_error, trajectory_error

    def wm_update(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply one world-model update; return its loss and last-step error as device scalars."""
        recent = 96 if self.config.real_value_weight else None
        window = self.buffer.sample_windows(
            self.config.wm_batch, self.config.wm_window, recent=recent
        )
        graph = self._wm_graph
        if graph is None:
            loss, last_error, trajectory_error = self._wm_loss_grads(window)
        else:
            loss, last_error, trajectory_error = graph.step(self._wm_loss_grads, window)
        self._last_wm_window = window
        if self.config.error_reset_weight:
            update = getattr(self.env, "update_supermimic_wm_errors", None)
            if update is None:
                raise TypeError(
                    "error_reset_weight requires update_supermimic_wm_errors on the env"
                )
            update(window["f"][:, 0], trajectory_error.detach())
        step_graph = self._wm_step_graph
        if step_graph is None:
            self._wm_step()
        else:
            step_graph.step(self._wm_step_body, {})
        mask = window["mask"][:, -1]
        mean_last_error = (last_error.detach() * mask).sum() / mask.sum().clamp(min=1)
        return loss.detach() / self.config.wm_window, mean_last_error

    def _wm_step(self) -> None:
        """Clip the world-model gradients and apply one optimizer step."""
        nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
        self.opt_wm.step()

    def _wm_step_body(self, _inputs: dict[str, Any]) -> tuple:
        # The ``optimizer_graph`` body: the eager step above, read by the graph.
        """The world-model step graph body."""
        self._wm_step()
        return ()

    def _snapshot_step(self, modules: list[nn.Module], optimizer: MuonAdam) -> Callable[[], None]:
        """Snapshot what an optimizer step mutates; return what restores it.

        ``CapturedUpdate`` runs its body for real three times on a side stream before
        recording it. A step moves the parameters, their gradients (the clipping), the
        optimizer state and, for the policy, the EMA together with the call counters
        ``_update_ema`` keeps on the host, so all of it is put back once the graph
        exists; the replay is then the single update the call performs.
        """
        tensors: list[torch.Tensor] = []
        for module in modules:
            parameters = list(module.parameters())
            tensors += parameters
            tensors += [parameter.grad for parameter in parameters if parameter.grad is not None]
            tensors += list(module.buffers())
        tensors += optimizer.state_tensors()
        restore_tensors = snapshot_tensors(tensors)
        ema_updates = self._ema_updates
        averaged = int(self.pi_avg.n_averaged) if self.pi_avg is not None else 0

        def restore() -> None:
            """Put back what the warm-up steps moved."""
            restore_tensors()
            self._ema_updates = ema_updates
            if self.pi_avg is not None:
                self.pi_avg.n_averaged.fill_(averaged)

        return restore

    def _advance_exam_schedule(self, iteration: int) -> None:
        """Activate exams at ``exam_start_iter`` and ramp the imagination share.

        Activation is a one-time, eager, iteration-boundary event: the env
        flips its persistent exam mask in place and resets the newly assigned
        rows onto clip first frames (margin mode selects those clips by
        failure-EMA priority). Afterwards only the device-side sampling
        probability changes, linearly from ``exam_frac`` to
        ``exam_share_ramp``, and — in margin mode — the exam clip table is
        re-selected every ``exam_clip_window`` iterations (eagerly, outside
        every captured segment; the activation iteration already selected).
        """
        if self._exam_rows_planned == 0:
            return
        if self._exam_rows == 0:
            if iteration < self.config.exam_start_iter:
                return
            assert isinstance(self.env, ExamEnv)
            self.env.enable_supermimic_exams(self._exam_rows_planned)
            self._exam_rows = self._exam_rows_planned
            if self._ep_step is not None:
                # The activation reset the exam rows: their episodes start over.
                self._ep_step[-self._exam_rows :] = 0
            # Both collect graphs recorded a Python branch on the exam rows; they warm
            # up and are recorded again on their next use.
            for graph in (self._collect_act_graph, self._collect_post_graph):
                if graph is not None:
                    graph.reset()
            self._exam_share = self.config.exam_frac
        if self.config.exam_share_ramp > 0.0:
            progress = (iteration - self.config.exam_start_iter) / self.config.exam_ramp_iters
            progress = min(max(progress, 0.0), 1.0)
            self._exam_share = self.config.exam_frac + progress * (
                self.config.exam_share_ramp - self.config.exam_frac
            )
        if (
            self._margin_exam_env is not None
            and iteration % self.config.exam_clip_window == 0
            and iteration != self.config.exam_start_iter
        ):
            mean_fail_ema = self._margin_exam_env.refresh_supermimic_exam_clips(self._exam_rows)
            # One host read per refresh window (never inside a captured
            # segment) so the log can watch the margin converge.
            self._exam_fail_ema = float(mean_fail_ema)

    def _sample_valid_starts(
        self, batch_size: int
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        # While exams run, prefer exam-row transitions for imagination starts
        # (BlinkMimic2's practice/exam start split).
        """Imagination starts whose rollouts stay inside their clips."""
        exam_rows = self._exam_rows if self._exam_share > 0.0 else 0
        history_length = self.mdp.history_length
        if self.config.no_sync:
            # Fixed-size selection without reading the valid count on the host: oversample by 2x,
            # stable-sort the valid starts first, and keep the leading ``batch_size``. Starts that
            # fail ``valid_imagination_start`` (for motion tracking: within ``horizon`` frames of a
            # clip end) are rare, so 2x is enough.
            start, history = self.buffer.sample_starts(
                2 * batch_size, history_length, exam_rows=exam_rows, exam_prob=self._exam_share
            )
            valid = self._start_valid_fn(start)
            indices = torch.sort((~valid).to(torch.uint8), stable=True).indices[:batch_size]
            return (
                {key: value[indices] for key, value in start.items()},
                {key: value[indices] for key, value in history.items()},
            )

        starts = []
        histories = []
        count = 0
        while count < batch_size:
            start, history = self.buffer.sample_starts(
                2 * batch_size, history_length, exam_rows=exam_rows, exam_prob=self._exam_share
            )
            valid = self._start_valid_fn(start)
            indices = valid.nonzero(as_tuple=False).squeeze(-1)[: batch_size - count]
            starts.append({key: value[indices] for key, value in start.items()})
            histories.append({key: value[indices] for key, value in history.items()})
            count += len(indices)

        def concatenate(parts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
            """Join the start dictionaries along the batch."""
            return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}

        return concatenate(starts), concatenate(histories)

    def _sample_policy_starts(
        self, batch_size: int
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Sample uniform starts or prioritized candidates with importance weights."""
        if (
            not self.config.prioritized_starts
            or self._priority_updates < self.config.priority_warmup
        ):
            start, history = self._sample_valid_starts(batch_size)
            return (
                start,
                history,
                torch.ones(batch_size, device=self.device),
                torch.zeros(batch_size, dtype=torch.long, device=self.device),
            )
        start, history = self._sample_valid_starts(4 * batch_size)
        with torch.no_grad():
            context = start.get("xi")
            normalized = None if context is None else self.mdp.normalize_context(context)
            features = self._batched_critic_input(
                self.codec.unflatten(start["s"]), _aux_of(start, self._aux_names), normalized
            )
            bins = value_quantile_bins(self.critic(features), self.config.priority_bins)
            probabilities = priority_probabilities(
                self._priority_gradient_ema, self.config.priority_uniform
            )
            indices = torch.multinomial(probabilities[bins], batch_size, replacement=False)
        weights = probabilities[bins[indices]].pow(-self.config.priority_beta)
        weights = weights / weights.mean()
        return (
            {key: value[indices] for key, value in start.items()},
            {key: value[indices] for key, value in history.items()},
            weights.detach(),
            bins[indices],
        )

    def _update_priority_gradient_ema(self, bins: torch.Tensor, norms: torch.Tensor) -> None:
        """Fold one rollout's median-capped action-gradient norms into value bins."""
        if not self.config.prioritized_starts:
            return
        bins = bins.long()
        sums = torch.zeros_like(self._priority_gradient_ema).scatter_add_(0, bins, norms.detach())
        counts = torch.zeros_like(self._priority_gradient_ema).scatter_add_(
            0, bins, torch.ones_like(norms)
        )
        means = sums / counts.clamp(min=1.0)
        self._priority_gradient_ema.copy_(
            torch.where(
                counts > 0,
                0.9 * self._priority_gradient_ema + 0.1 * means,
                self._priority_gradient_ema,
            )
        )
        self._priority_updates += 1

    def _start_valid(self, start: dict[str, torch.Tensor]) -> torch.Tensor:
        """Whether a rollout of ``horizon`` steps may start at each sampled state."""
        return self.mdp.valid_imagination_start(
            self.codec.unflatten(start["s"]),
            _aux_of(start, self._aux_names),
            self.config.horizon,
        )

    def _pi_loss_grads(
        self,
        start: dict[str, torch.Tensor],
        history: dict[str, torch.Tensor],
        normalized_context: torch.Tensor | None,
        v_mean: torch.Tensor,
        v_std: torch.Tensor,
        set_to_none: bool,
        capturable: bool,
        importance_weights: torch.Tensor | None = None,
    ) -> tuple[Any, ...]:
        """Imagination rollout, policy objective and its backward.

        Shared by the eager path and the ``policy_graph`` replay, so the captured
        computation is the eager one by construction. ``v_mean`` / ``v_std`` are
        arguments because the graph has to read them from persistent buffers, and
        ``capturable`` swaps the survival cumprod for the variant whose backward can be
        captured (ATen's synchronizes with the host).
        """
        state = self.codec.unflatten(start["s"])
        context, previous_action = start.get("xi"), start.get("a_prev")
        uses_previous = self.mdp.uses_previous_action
        aux: Aux = _aux_of(start, self._aux_names)
        with torch.no_grad():
            obs_hist = self.mdp.observe(
                self.codec.unflatten(history["s"]),
                history.get("a_prev"),
                history.get("xi"),
                _aux_of(history, self._aux_names),
            )
        obs_hist = self.mdp.add_noise(obs_hist)

        batch_size = self.config.pi_batch
        goal = self.mdp.goal(state, aux)
        initial_state = state
        self._rollout_action_grad_sq = (
            torch.zeros(batch_size, device=self.device) if self.config.prioritized_starts else None
        )
        self._sobolev_adjoints = None
        self._sobolev_survival = None
        self._rollout_weights = (
            torch.ones(batch_size, device=self.device)
            if importance_weights is None
            else importance_weights
        )
        states, actions, previous_actions, all_aux = [], [], [], []
        for _ in range(self.config.horizon):
            if uses_previous:
                previous_actions.append(previous_action)
            state, previous_action, obs_hist, aux, goal = self._imag_step_fn(
                state,
                obs_hist,
                previous_action,
                context,
                aux,
                normalized_context,
                goal,
            )
            states.append(state)
            actions.append(previous_action)
            all_aux.append(aux)

        def flatten(parts: list[torch.Tensor]) -> torch.Tensor:
            """Stack the horizon's tensors and flatten them into one batch."""
            return torch.stack(parts).flatten(0, 1)

        all_states = state_stack(states)
        flat_aux = {
            name: flatten([step_aux[name] for step_aux in all_aux]) for name in self._aux_names
        }
        rewards, dones = self._batched_reward_term(
            all_states,
            flat_aux,
            flatten(cast(list[torch.Tensor], actions)),
            flatten(cast(list[torch.Tensor], previous_actions)) if uses_previous else None,
        )
        rewards = rewards.view(self.config.horizon, batch_size)
        dones = dones.view(self.config.horizon, batch_size)
        alive = cumprod_without_host_sync(1 - dones) if capturable else torch.cumprod(1 - dones, 0)
        continuation = torch.cat((torch.ones(1, batch_size, device=self.device), alive[:-1]), 0)
        discount = self.config.gamma ** torch.arange(
            self.config.horizon, device=self.device, dtype=torch.float32
        ).unsqueeze(-1)
        # BlinkMimic2-style actor-only failure penalty: the imagined reward
        # used by the policy objective is shaped by the soft-termination
        # probability, while the critic below keeps learning the plain
        # tracking reward (``detached_rewards``).
        if self.config.fail_penalty:
            actor_rewards = rewards - self.config.fail_penalty * dones
        else:
            actor_rewards = rewards
        objective = (discount * continuation * actor_rewards).sum(0)
        survival = alive[-1]
        reward_sum = (continuation * rewards).detach().sum(0)
        detached_rewards, detached_dones = rewards.detach(), dones.detach()
        if not self.config.no_critic:
            bootstrap = self.critic(self._critic_input_fn(state, aux, normalized_context))
            objective = objective + (self.config.gamma**self.config.horizon) * survival * (
                bootstrap * v_std + v_mean
            )
        loss = -(objective * self._rollout_weights).mean()
        if self.config.sobolev_weight:
            for imagined in states[:-1]:
                state_retain_grad(imagined)
        self.opt_pi.zero_grad(set_to_none=set_to_none)
        loss.backward()
        if self.config.sobolev_weight:
            self._sobolev_adjoints = state_stack(
                [state_detach(state_grad(imagined)) for imagined in states[:-1]]
            )
            self._sobolev_survival = continuation[:-1].detach().flatten()
        return (
            loss,
            initial_state,
            states,
            all_aux,
            reward_sum,
            detached_rewards,
            detached_dones,
            survival,
        )

    def _pi_graph_body(self, inputs: dict[str, Any]) -> tuple[Any, ...]:
        # ``set_to_none=False`` keeps every gradient at the address the captured graph
        # writes to; the eager clip and optimizer step outside the graph read it.
        """The policy graph body: ``_pi_loss_grads`` with persistent gradients."""
        return self._pi_loss_grads(
            inputs["start"],
            inputs["history"],
            inputs.get("normalized_context"),
            inputs["v_mean"],
            inputs["v_std"],
            set_to_none=False,
            capturable=True,
        )

    def _pi_step(self) -> torch.Tensor:
        """Clip the policy gradients, apply the optimizer step and advance the EMA.

        Returns the total gradient norm before clipping. With ``no_sync`` a non-finite
        gradient zeroes the step on the device instead of skipping it on the host.
        """
        grad_norm = nn.utils.clip_grad_norm_(self.actor_module.parameters(), 1.0)
        nn.utils.clip_grad_value_(self.actor_module.parameters(), 0.1)
        if self.config.no_sync:
            # Skip a non-finite update without reading the norm on the host: zero the
            # gradients on-device instead of branching on ``torch.isfinite``.
            finite = torch.isfinite(grad_norm)
            for parameter in self.actor_module.parameters():
                if parameter.grad is not None:
                    parameter.grad.copy_(torch.where(finite, parameter.grad, 0.0))
            self.opt_pi.step()
        elif torch.isfinite(grad_norm):
            self.opt_pi.step()
        if self.pi_avg is not None:
            self._update_ema()
        return grad_norm

    def _pi_step_body(self, _inputs: dict[str, Any]) -> tuple[torch.Tensor]:
        # The ``optimizer_graph`` body: ``_pi_step``, which reads nothing on the host
        # in its ``no_sync`` form (``optimizer_graph`` requires that setting).
        """The policy step graph body."""
        return (self._pi_step(),)

    def _pi_step_replayed(self) -> torch.Tensor:
        """``_pi_step`` through the ``optimizer_graph`` graph."""
        step_graph = self._pi_step_graph
        assert step_graph is not None
        python_ran = step_graph.warming_up
        grad_norm = step_graph.step(self._pi_step_body, {})[0]
        if self.pi_avg is not None and not python_ran:
            # The EMA's call counters are host state, which a replay cannot advance.
            self._ema_updates += 1
            self.pi_avg.n_averaged += 1
        return grad_norm

    def policy_update(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply one policy and critic update; return device scalars.

        ``(policy loss, value loss, imagined reward, policy gradient norm, imagined survival)``.
        """
        start, history, importance_weights, priority_bins = self._sample_policy_starts(
            self.config.pi_batch
        )
        context = start.get("xi")
        normalized_context = None if context is None else self.mdp.normalize_context(context)
        batch_size = self.config.pi_batch
        _set_requires_grad(self.wm, False)
        _set_requires_grad(self.critic, False)
        graph = self._pi_graph
        try:
            if graph is None:
                (
                    loss,
                    initial_state,
                    states,
                    all_aux,
                    reward_sum,
                    detached_rewards,
                    detached_dones,
                    survival,
                ) = self._pi_loss_grads(
                    start,
                    history,
                    normalized_context,
                    self._v_mean,
                    self._v_std,
                    set_to_none=True,
                    capturable=False,
                    importance_weights=importance_weights,
                )
            else:
                # ``_v_mean`` / ``_v_std`` are rebound every iteration by the critic
                # targets below; copying them into the graph's input buffers is what
                # keeps the replayed objective reading the current values.
                (
                    loss,
                    initial_state,
                    states,
                    all_aux,
                    reward_sum,
                    detached_rewards,
                    detached_dones,
                    survival,
                ) = graph.step(
                    self._pi_graph_body,
                    {
                        "start": start,
                        "history": history,
                        # A graph input is a tensor buffer; a task without a context has none.
                        **(
                            {}
                            if normalized_context is None
                            else {"normalized_context": normalized_context}
                        ),
                        "v_mean": self._v_mean,
                        "v_std": self._v_std,
                    },
                )
            step_graph = self._pi_step_graph
            grad_norm = self._pi_step() if step_graph is None else self._pi_step_replayed()
        finally:
            _set_requires_grad(self.wm, True)
            _set_requires_grad(self.critic, True)
        if self._rollout_action_grad_sq is not None:
            self._update_priority_gradient_ema(priority_bins, self._rollout_action_grad_sq.sqrt())
        self._rollout_action_grad_sq = None

        value_loss = torch.zeros((), device=self.device)
        if not self.config.no_critic:
            with torch.no_grad():
                critic_states = state_rollout(initial_state, states)
                # Time-major like ``critic_states``: the start, then every imagined
                # step, each over the batch. Only those two axes are flattened, so an
                # auxiliary tensor keeps its per-state shape beside its state's row.
                critic_aux = {
                    name: torch.cat(
                        (start[name].unsqueeze(0), torch.stack([step[name] for step in all_aux])),
                        0,
                    ).flatten(0, 1)
                    for name in self._aux_names
                }
                critic_context = (
                    None
                    if normalized_context is None
                    else normalized_context.unsqueeze(0)
                    .expand(self.config.horizon + 1, -1, -1)
                    .flatten(0, 1)
                )
                critic_input = self._batched_critic_input(
                    critic_states, critic_aux, critic_context
                ).view(self.config.horizon + 1, batch_size, -1)
            self.critic.update_normalizer(critic_input)
            with torch.no_grad():
                values = self.critic(critic_input) * self._v_std + self._v_mean
                target = values[-1]
                targets = []
                for index in range(self.config.horizon - 1, -1, -1):
                    target = detached_rewards[index] + self.config.gamma * (
                        1 - detached_dones[index]
                    ) * ((1 - self.config.lam) * values[index + 1] + self.config.lam * target)
                    targets.append(target)
                targets = torch.stack(targets[::-1])
                if self.config.normalize_values:
                    target_mean = targets.mean()
                    target_std = targets.std().clamp(min=1e-2)
                    if not self._v_init:
                        self._v_mean = target_mean.detach()
                        self._v_std = target_std.detach()
                        self._v_init = True
                    else:
                        self._v_mean = (1 - self._v_ema) * self._v_mean + self._v_ema * target_mean
                        self._v_std = (
                            ((1 - self._v_ema) * self._v_std**2 + self._v_ema * target_std**2)
                            .sqrt()
                            .clamp(min=1e-2)
                        )
                    targets = ((targets - self._v_mean) / self._v_std).clamp(-20.0, 20.0)
            flat_input = critic_input[:-1].reshape(-1, critic_input.shape[-1])
            flat_targets = targets.reshape(-1)
            num_samples = flat_input.shape[0]
            minibatch_size = num_samples // self.config.critic_minibatches
            if minibatch_size == 0:
                raise ValueError("critic_minibatches exceeds the number of imagined transitions")
            if self._fidelity_critic:
                value_loss = self._fit_fidelity_critic(
                    flat_input,
                    flat_targets,
                    critic_states,
                    critic_aux,
                    critic_context,
                )
            elif self._critic_graph_enabled:
                value_loss = self._critic_train_graph(flat_input, flat_targets, num_samples)
            else:
                for _ in range(self.config.critic_epochs):
                    permutation = torch.randperm(num_samples, device=self.device)
                    for index in range(self.config.critic_minibatches):
                        indices = permutation[index * minibatch_size : (index + 1) * minibatch_size]
                        value_loss = (
                            (self.critic(flat_input[indices]) - flat_targets[indices]) ** 2
                        ).mean()
                        self.opt_v.zero_grad(set_to_none=True)
                        value_loss.backward()
                        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                        self.opt_v.step()
            self._update_target_critic()
        if self.idm is not None and self.iteration < self.config.idm_steps:
            self._idm_update()

        imagined_reward = (reward_sum / self.config.horizon / self.mdp.max_step_reward).mean()
        return (
            loss.detach(),
            value_loss.detach(),
            imagined_reward,
            grad_norm.detach(),
            survival.mean().detach(),
        )

    def _real_value_batch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Build physical TD targets from the world model's recent real window."""
        if not self.config.real_value_weight:
            return None
        if self._last_wm_window is None:
            raise RuntimeError("real-value TD requires a world-model window first")
        window = self._last_wm_window
        length = self.config.real_value_window
        if window["r"].shape[1] != length:
            raise ValueError("real_value_window must equal wm_window in this training path")
        with torch.no_grad():
            initial = self.codec.unflatten(window["s"][:, 0])
            initial_aux = {name: window[name][:, 0] for name in self._aux_names}
            context = window.get("xi")
            initial_context = None if context is None else context[:, 0]
            initial_input = self._batched_critic_input(
                initial,
                initial_aux,
                None if initial_context is None else self.mdp.normalize_context(initial_context),
            )
            last = self.codec.unflatten(window["s1"][:, -1])
            last_aux = {name: window[name][:, -1] for name in self._aux_names}
            last_aux = dict(self.mdp.advance_aux(last_aux))
            last_context = None if context is None else context[:, -1]
            last_input = self._batched_critic_input(
                last,
                last_aux,
                None if last_context is None else self.mdp.normalize_context(last_context),
            )
            critic = self.target_critic or self.critic
            bootstrap = critic(last_input)
            truncated = window["truncated"]
            hard = window["done"] & ~truncated
            target = real_value_targets(
                window["r"] * window["mask"],
                hard,
                bootstrap,
                self.config.gamma,
            )
            valid = ~truncated.any(dim=1)
        return initial_input, target, valid

    def _failure_batch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Build discounted real failure targets over sixteen-step windows."""
        if not self.config.failure_weight:
            return None
        window = self.buffer.sample_windows(
            self.config.wm_batch, self.config.failure_window, recent=192
        )
        with torch.no_grad():
            inputs = []
            context = window.get("xi")
            for index in range(self.config.failure_window):
                normalized = (
                    None if context is None else self.mdp.normalize_context(context[:, index])
                )
                inputs.append(
                    self._critic_input_fn(
                        self.codec.unflatten(window["s"][:, index]),
                        {name: window[name][:, index] for name in self._aux_names},
                        normalized,
                    )
                )
            last_aux = {name: window[name][:, -1] for name in self._aux_names}
            last_aux = dict(self.mdp.advance_aux(last_aux))
            last_context = None if context is None else context[:, -1]
            last_input = self._critic_input_fn(
                self.codec.unflatten(window["s1"][:, -1]),
                last_aux,
                None if last_context is None else self.mdp.normalize_context(last_context),
            )
            critic = self.target_critic or self.critic
            if not isinstance(critic, FactoredCritic):
                raise TypeError("failure training requires FactoredCritic")
            _, bootstrap = critic.heads(last_input)
            truncated = window["truncated"]
            hard = window["done"] & ~truncated
            target, valid_window = failure_targets(
                hard, truncated, bootstrap, self.config.failure_gamma
            )
            valid = valid_window.unsqueeze(1) & window["mask"].bool()
        return torch.stack(inputs, dim=1), target, valid

    def _prepare_sobolev(
        self,
        critic_states: Any,
        critic_aux: Aux,
        critic_context: torch.Tensor | None,
    ) -> tuple[Any, Aux, torch.Tensor | None, Any, list[torch.Tensor]] | None:
        """Select a capped adjoint minibatch and detach its states for second-order differentiation."""
        if not self.config.sobolev_weight:
            return None
        if self._sobolev_adjoints is None or self._sobolev_survival is None:
            raise RuntimeError("Sobolev training needs adjoints from the policy backward")
        valid = (self._sobolev_survival >= self.config.sobolev_min_survival).nonzero().squeeze(-1)
        if valid.numel() == 0:
            return None
        if valid.numel() > self.config.sobolev_cap:
            order = torch.randperm(valid.numel(), device=self.device)[: self.config.sobolev_cap]
            valid = valid[order]
        batch_size = self.config.pi_batch
        states = state_detach(state_index(critic_states, valid + batch_size), requires_grad=True)
        aux = {name: value[valid + batch_size] for name, value in critic_aux.items()}
        context = None if critic_context is None else critic_context[valid + batch_size]
        adjoints = state_index(self._sobolev_adjoints, valid)
        horizon = self.config.horizon
        times = (
            torch.arange(1, horizon, device=self.device)
            .unsqueeze(1)
            .expand(horizon - 1, batch_size)
            .flatten()[valid]
        )
        weights = self._rollout_weights.unsqueeze(0).expand(horizon - 1, -1).flatten()[valid]
        survival = self._sobolev_survival[valid]
        denominator = self.config.gamma ** times.float() * survival * weights
        factor = -batch_size / denominator.clamp(min=1e-6)
        target = tuple(
            tensor * factor.reshape((-1,) + (1,) * (tensor.ndim - 1))
            for tensor in state_tensors(adjoints)
        )
        std = self._state_norm.std()
        joints = self.codec.action_dim
        scales = [
            std[:3],
            std[3:7].mean().expand(3, 3),
            std[7:10],
            std[10:13],
            std[13 : 13 + joints],
            std[13 + joints :],
        ]
        return states, aux, context, target, [value.detach() for value in scales]

    def _sobolev_loss(self, prepared) -> torch.Tensor:
        """Align physical-state value Jacobians with the policy rollout adjoints."""
        states, aux, context, target, scales = prepared
        features = self._batched_critic_input(states, aux, context)
        value = self.critic(features)
        inputs = state_leaves(states)
        gradients = torch.autograd.grad(
            value.sum(), inputs, create_graph=True, retain_graph=True, allow_unused=True
        )
        gradients = [
            torch.zeros_like(input_value) if gradient is None else gradient
            for input_value, gradient in zip(inputs, gradients, strict=True)
        ]
        losses = [
            ((gradient - target_value) * scale).square().mean()
            for gradient, target_value, scale in zip(
                gradients, state_tensors(target), scales, strict=True
            )
        ]
        return torch.stack(losses).mean()

    def _fit_fidelity_critic(
        self,
        flat_input: torch.Tensor,
        flat_targets: torch.Tensor,
        critic_states: Any,
        critic_aux: Aux,
        critic_context: torch.Tensor | None,
    ) -> torch.Tensor:
        """Fit imagined GAE, real TD, failure, and Sobolev losses with FIFO replay."""
        self._critic_fifo.append((flat_input.detach(), flat_targets.detach()))
        self._critic_fifo = self._critic_fifo[-self.config.critic_replay_slots :]
        replay_input = torch.cat([item[0] for item in self._critic_fifo])
        replay_targets = torch.cat([item[1] for item in self._critic_fifo])
        real = self._real_value_batch()
        failure = self._failure_batch()
        sobolev = self._prepare_sobolev(critic_states, critic_aux, critic_context)
        count = replay_input.shape[0]
        minibatch_size = count // self.config.critic_minibatches
        if minibatch_size == 0:
            raise ValueError("critic_minibatches exceeds the replay transitions")
        value_loss = torch.zeros((), device=self.device)
        for _ in range(self.config.critic_epochs):
            permutation = torch.randperm(count, device=self.device)
            for index in range(self.config.critic_minibatches):
                indices = permutation[index * minibatch_size : (index + 1) * minibatch_size]
                imagined_loss = (
                    (self.critic(replay_input[indices]) - replay_targets[indices]) ** 2
                ).mean()
                value_loss = imagined_loss
                if real is not None:
                    real_input, real_target, real_valid = real
                    picked = torch.randint(
                        real_input.shape[0], (minibatch_size,), device=self.device
                    )
                    real_loss = (
                        (self.critic(real_input[picked]) - real_target[picked]).square()
                        * real_valid[picked]
                    ).sum() / real_valid[picked].sum().clamp(min=1.0)
                    value_loss = value_loss + self.config.real_value_weight * real_loss
                if failure is not None:
                    failure_input, failure_target, failure_valid = failure
                    failure_samples = min(minibatch_size, self.config.wm_batch)
                    picked = torch.randint(
                        failure_input.shape[0], (failure_samples,), device=self.device
                    )
                    if not isinstance(self.critic, FactoredCritic):
                        raise TypeError("failure training requires FactoredCritic")
                    logits = self.critic.logits(failure_input[picked])[..., 1]
                    valid = failure_valid[picked]
                    failure_loss = (
                        torch.nn.functional.binary_cross_entropy_with_logits(
                            logits, failure_target[picked], reduction="none"
                        )
                        * valid
                    ).sum() / valid.sum().clamp(min=1.0)
                    value_loss = value_loss + self.config.failure_weight * failure_loss
                if sobolev is not None and index == 0:
                    value_loss = value_loss + self.config.sobolev_weight * self._sobolev_loss(
                        sobolev
                    )
                self.opt_v.zero_grad(set_to_none=True)
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.opt_v.step()
        return value_loss.detach()

    @torch.no_grad()
    def _update_target_critic(self) -> None:
        """Polyak-update the target critic and synchronize its input normalizer."""
        if self.target_critic is None:
            return
        tau = self.config.critic_target_tau
        for target, live in zip(
            [*self.target_critic.parameters(), *self.target_critic.buffers()],
            [*self.critic.parameters(), *self.critic.buffers()],
            strict=True,
        ):
            if target.is_floating_point():
                target.lerp_(live, tau)
            else:
                target.copy_(live)

    def _idm_update(self) -> None:
        """Fit the vanishing residual inverse-dynamics prior on recent real actions."""
        if self.idm is None or self.opt_idm is None:
            return
        window = self.buffer.sample_windows(self.config.wm_batch, 1, recent=self.config.idm_window)
        with torch.no_grad():
            state = self.codec.unflatten(window["s"][:, 0])
            aux = {name: window[name][:, 0] for name in self._aux_names}
            context = window["xi"][:, 0]
            normalized = self.mdp.normalize_context(context)
            inputs = cast(Any, self.mdp).idm_input(state, aux, context, normalized)
            base = cast(Any, self.mdp).idm_kinematic_action(state, aux, context)
            target = (window["a"][:, 0] - base).clamp(-2.0, 2.0)
        loss = (self.idm(inputs) - target).square().mean()
        self.opt_idm.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.idm.parameters(), 1.0)
        self.opt_idm.step()
        self._idm_loss = loss.detach()

    @torch.no_grad()
    def _update_ema(self) -> None:
        """Advance the EMA of the policy by one call.

        The update of ``AveragedModel.update_parameters`` with ``use_buffers=True``: the first
        call copies the live weights and buffers, every later call moves each floating-point
        tensor towards the live one by ``1 - pi_ema``. torch's version decides between the two
        by reading its ``n_averaged`` counter, which lives on the device, twice per call; that
        drains the GPU queue at the end of every iteration. The call count is kept on the host
        here and the math is unchanged.
        """
        assert self.pi_avg is not None
        averaged = self.pi_avg.module
        targets = list(averaged.parameters()) + list(averaged.buffers())
        sources = list(self.actor_module.parameters()) + list(self.actor_module.buffers())
        if self._ema_updates == 0:
            torch._foreach_copy_(targets, sources)  # pyright: ignore[reportPrivateImportUsage]
        else:
            decay = self.config.pi_ema
            numeric = [t.is_floating_point() or t.is_complex() for t in targets]
            # The foreach ops are torch's own batched form of the per-tensor update.
            torch._foreach_lerp_(  # pyright: ignore[reportPrivateImportUsage]
                [t for t, keep in zip(targets, numeric, strict=True) if keep],
                [s for s, keep in zip(sources, numeric, strict=True) if keep],
                1.0 - decay,
            )
            for target, source, keep in zip(targets, sources, numeric, strict=True):
                if not keep:
                    target.copy_(target * decay + source * (1.0 - decay))
        self._ema_updates += 1
        self.pi_avg.n_averaged += 1

    def _sync_critic_lr(self) -> None:
        """Push the param group's learning rate into the device tensor the graph reads.

        ``train()`` re-binds a Python float on the group every iteration (cosine decay) and a
        resume re-binds the checkpoint's value, so the tensor is refreshed from the group
        whenever the two went apart, and becomes the group's lr again.
        """
        group = self.opt_v.param_groups[0]
        if group["lr"] is not self._v_lr:
            if isinstance(group["lr"], torch.Tensor):
                self._v_lr.copy_(group["lr"])
            else:
                self._v_lr.fill_(group["lr"])
            group["lr"] = self._v_lr

    def _critic_graph_tensors(self) -> list[torch.Tensor]:
        """Return the storages a captured critic graph is bound to."""
        tensors = self._critic_params + self._critic_buffers
        for parameter in self._critic_params:
            state = self.opt_v.state.get(parameter)
            if state:
                tensors.extend(state.values())
        return tensors

    def _critic_train_captured(
        self, flat_input: torch.Tensor, flat_targets: torch.Tensor, permutations: torch.Tensor
    ) -> torch.Tensor:
        """Run the minibatch loop on static buffers; this is what the CUDA graph records.

        It mirrors the eager loop step by step, with two substitutions that leave the math
        bit-identical:

        * ``zero_grad(set_to_none=True)`` becomes an in-place zeroing: a captured graph
          cannot drop and re-allocate its gradients, so they are persistent buffers that
          backward accumulates into exactly as it would into fresh ones.
        * The input normalizer is frozen for the whole loop, and autocast casts the same
          minibatch to the same dtype in every epoch. The eager loop re-normalizes and
          re-casts each sample once per epoch; here every sample is normalized (and cast)
          once per iteration, right after the gather. Both are elementwise per sample, so
          every minibatch sees exactly the values ``self.critic`` would produce, with a
          fraction of the memory traffic (the loop is bandwidth-bound on its [16384, 834]
          input).
        """
        minibatch_size = flat_input.shape[0] // self.config.critic_minibatches
        normalized = self.critic.norm(flat_input)
        if self.critic.amp_dtype is not None:
            normalized = normalized.to(self.critic.amp_dtype)
        value_loss = torch.zeros((), device=self.device)
        for permutation in permutations:
            for index in range(self.config.critic_minibatches):
                indices = permutation[index * minibatch_size : (index + 1) * minibatch_size]
                prediction = run_mlp(self.critic.net, normalized[indices], self.critic.amp_dtype)
                value_loss = ((prediction.squeeze(-1) - flat_targets[indices]) ** 2).mean()
                for parameter in self._critic_params:
                    assert parameter.grad is not None  # allocated before the capture
                    parameter.grad.zero_()
                value_loss.backward()
                nn.utils.clip_grad_norm_(self._critic_params, 1.0)
                self.opt_v.step()
        return value_loss.detach()

    def _critic_train_eagerly(
        self, flat_input: torch.Tensor, flat_targets: torch.Tensor, permutations: torch.Tensor
    ) -> torch.Tensor:
        """The captured loop, stepped from Python: for a graph over ROCm's node budget.

        The optimizer stays the capturable one (its learning rate is the device tensor
        ``_sync_critic_lr`` refreshes), and the gradients were allocated before the capture
        that was refused, so the loop runs as it would have been recorded.
        """
        return self._critic_train_captured(flat_input, flat_targets, permutations)

    def _capture_critic_graph(
        self, flat_input: torch.Tensor, flat_targets: torch.Tensor, permutations: torch.Tensor
    ) -> _CriticGraph | None:
        """Warm up on a side stream, then capture the whole loop into one CUDA graph.

        Warm-up steps execute for real (they create cuBLAS workspaces and the lazily
        allocated Adam state), so the critic parameters, its normalizer buffers, and the
        optimizer state are snapshotted first and restored in place afterwards; state the
        warm-up created is reset to the zeros a fresh Adam starts from. Nothing here touches
        the RNG. Returns ``None`` when the graph is over ROCm's node budget.
        """
        params, buffers = self._critic_params, self._critic_buffers
        for parameter in params:
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
        live = params + buffers
        saved = [tensor.detach().clone() for tensor in live]
        saved_state = [
            {name: value.detach().clone() for name, value in self.opt_v.state.get(p, {}).items()}
            for p in params
        ]
        state = _CriticGraph(
            key=(
                tuple(flat_input.shape),
                tuple(flat_targets.shape),
                tuple(permutations.shape),
            ),
            graph=torch.cuda.CUDAGraph(keep_graph=is_rocm()),  # kept for the ROCm size check
            input=flat_input.clone(),
            targets=flat_targets.clone(),
            permutations=permutations.clone(),
            loss=torch.zeros((), device=self.device),
            tensors=[],
        )
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    state.loss = self._critic_train_captured(
                        state.input, state.targets, state.permutations
                    )
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(state.graph, stream=capture_stream(stream)):
                state.loss = self._critic_train_captured(
                    state.input, state.targets, state.permutations
                )
        finally:
            with torch.no_grad():
                for tensor, snapshot in zip(live, saved, strict=True):
                    tensor.copy_(snapshot)
                for parameter, snapshot in zip(params, saved_state, strict=True):
                    for name, value in self.opt_v.state.get(parameter, {}).items():
                        if name in snapshot:
                            value.copy_(snapshot[name])
                        else:
                            value.zero_()
        if over_rocm_node_budget(state.graph):
            state.graph.reset()
            return None
        state.tensors = self._critic_graph_tensors()
        return state

    def _critic_train_graph(
        self,
        flat_input: torch.Tensor,
        flat_targets: torch.Tensor,
        num_samples: int,
    ) -> torch.Tensor:
        """Draw the permutations like the eager loop and replay the captured update."""
        # Same calls with the same shapes as the eager loop, so the global generator is
        # consumed identically and a seeded run sees the same minibatches. The captured
        # graph itself draws no random numbers.
        permutations = torch.stack(
            [
                torch.randperm(num_samples, device=self.device)
                for _ in range(self.config.critic_epochs)
            ]
        )
        key = (
            tuple(flat_input.shape),
            tuple(flat_targets.shape),
            tuple(permutations.shape),
        )
        # Before any capture: the graph must record the fused Adam reading the lr tensor, so
        # the tensor has to be the group's lr by then (a float on the group would be baked in).
        self._sync_critic_lr()
        tensors = self._critic_graph_tensors()
        state = self._critic_graph_state
        if state is None and self._critic_graph_refused:
            return self._critic_train_eagerly(flat_input, flat_targets, permutations)
        if (
            state is None
            or state.key != key
            or len(tensors) != len(state.tensors)
            or any(a is not b for a, b in zip(tensors, state.tensors))
        ):
            state = self._critic_graph_state = self._capture_critic_graph(
                flat_input, flat_targets, permutations
            )
            if state is None:
                self._critic_graph_refused = True
                return self._critic_train_eagerly(flat_input, flat_targets, permutations)
        state.input.copy_(flat_input)
        state.targets.copy_(flat_targets)
        state.permutations.copy_(permutations)
        self._critic_replay.replay(state.graph)
        # Every replay rewrites this buffer, while ``train()`` keeps the loss until the next
        # log point: hand out a private copy.
        return state.loss.clone()

    def lr_at(self, iteration: int) -> float:
        """Return the learning rate of ``iteration`` under the configured schedule."""
        if self.config.lr_schedule == "constant":
            return self.config.lr
        minimum = self.config.lr_min if self.config.lr_min is not None else self.config.lr * 0.03
        if iteration < self.config.lr_anneal_start:
            return self.config.lr
        if iteration >= self.config.lr_decay_iters:
            return minimum
        span = self.config.lr_decay_iters - self.config.lr_anneal_start
        progress = (iteration - self.config.lr_anneal_start) / span
        ratio = minimum / self.config.lr
        return self.config.lr * (ratio + (1.0 - ratio) * 0.5 * (1 + math.cos(math.pi * progress)))

    def _set_learning_rates(self, learning_rate: float) -> None:
        """Write the iteration's learning rate to every optimizer."""
        for optimizer in (self.opt_wm, self.opt_pi, self.opt_v):
            if isinstance(optimizer, MuonAdam):
                optimizer.set_lr(learning_rate)
            else:
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

    def state_dict(self, *, optimizers: bool = True) -> dict[str, Any]:
        """Return the learner state; ``optimizers=False`` leaves out what only resuming needs.

        ``models["policy"]`` is the deployed policy: the EMA when ``pi_ema`` is
        set (the live policy is then ``models["policy_live"]``), else the live one.
        """
        models: dict[str, Any] = {
            "world_model": self.wm.state_dict(),
            "policy": (
                self.pi_avg.module.state_dict()
                if self.pi_avg is not None
                else self.actor_module.state_dict()
            ),
            "critic": self.critic.state_dict(),
        }
        if self.pi_avg is not None:
            models["policy_live"] = self.actor_module.state_dict()
        if self.target_critic is not None:
            models["target_critic"] = self.target_critic.state_dict()
        if self.idm is not None:
            models["idm"] = self.idm.state_dict()
        state: dict[str, Any] = {
            "format": CHECKPOINT_FORMAT,
            "algorithm": ALGORITHM,
            "config": asdict(self.config),
            "task": task_spec(self.mdp),
            "iteration": self.iteration,
            "wall_time": self.wall_time,
            "sim_steps": self.sim_steps,
            "models": models,
            "value_scale": {
                "mean": self._v_mean,
                "std": self._v_std,
                "initialized": self._v_init,
            },
            "ema_updates": self._ema_updates,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if self._fidelity_policy or self._fidelity_critic or self.config.idm_prior:
            state["priority_gradient_ema"] = self._priority_gradient_ema
            state["priority_updates"] = self._priority_updates
            state["state_norm"] = self._state_norm.state_dict()
        if optimizers and (
            isinstance(self.config, JointAttentionConfig)
            or self._fidelity_policy
            or self._fidelity_critic
            or self.config.idm_prior
        ):
            state["rng_state"] = _capture_rng_state()
            if self.pi_avg is not None:
                state["pi_avg_n_averaged"] = self.pi_avg.n_averaged
            if isinstance(self.config, JointAttentionConfig) and self.config.checkpoint_replay:
                state["replay"] = {
                    "steps": self.buffer.steps,
                    "num_envs": self.buffer.num_envs,
                    "ptr": self.buffer.ptr,
                    "size": self.buffer.size,
                    "data": {k: v[: self.buffer.size].cpu() for k, v in self.buffer.data.items()},
                }
        if optimizers:
            state["optimizers"] = {
                "world_model": self.opt_wm.state_dict(),
                "policy": self.opt_pi.state_dict(),
                "critic": self.opt_v.state_dict(),
            }
            if self.opt_idm is not None:
                state["optimizers"]["idm"] = self.opt_idm.state_dict()
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a full training state (with optimizers); continue at its iteration."""
        if state.get("format") != CHECKPOINT_FORMAT or state.get("algorithm") != ALGORITHM:
            raise ValueError(
                f"not a SuperMimic checkpoint of format {CHECKPOINT_FORMAT} "
                f"(format={state.get('format')!r}, algorithm={state.get('algorithm')!r})"
            )
        mismatches = spec_mismatches(dict(state["task"]), task_spec(self.mdp))
        if mismatches:
            raise ValueError(
                "the checkpoint was trained on another task contract: " + "; ".join(mismatches)
            )
        if "optimizers" not in state:
            raise ValueError("resuming needs a checkpoint saved with its optimizer state")
        config = state["config"]
        policy_type = "joint" if isinstance(self.config, JointAttentionConfig) else "mlp"
        if config.get("policy_type", "mlp") != policy_type:
            raise ValueError("Cannot resume with a different algo.policy_type")
        if "rng_state" in state:
            for name, expected in asdict(self.config).items():
                if name in {
                    "checkpoint_replay",
                    "compile",
                    "critic_update",
                    "wm_graph",
                    "policy_graph",
                    "optimizer_graph",
                    "collect_graph",
                    "stats_on_device",
                    "inductor_cpp_wrapper",
                }:
                    continue
                if name in config and config[name] != expected:
                    raise ValueError(f"Cannot resume with a different algo.{name}")
        replay = state.get("replay")
        if replay is not None:
            if (replay["steps"], replay["num_envs"]) != (self.buffer.steps, self.buffer.num_envs):
                raise ValueError("Cannot resume with a different replay buffer shape")
            size, ptr = replay["size"], replay["ptr"]
            if not 0 <= size <= self.buffer.steps or not 0 <= ptr < self.buffer.steps:
                raise ValueError("Invalid replay buffer position in checkpoint")
            data = replay["data"]
            if data.keys() != self.buffer.data.keys() or any(
                data[key].shape != target[:size].shape or data[key].dtype != target.dtype
                for key, target in self.buffer.data.items()
            ):
                raise ValueError("Cannot resume with a different replay layout")
        models = state["models"]
        self.wm.load_state_dict(models["world_model"])
        self.actor_module.load_state_dict(
            models["policy_live"] if "policy_live" in models else models["policy"]
        )
        if self.pi_avg is not None:
            self.pi_avg.module.load_state_dict(models["policy"])
        self.critic.load_state_dict(models["critic"])
        if self.target_critic is not None:
            self.target_critic.load_state_dict(models["target_critic"])
        if self.idm is not None:
            self.idm.load_state_dict(models["idm"])
        optimizers = state["optimizers"]
        self.opt_wm.load_state_dict(optimizers["world_model"])
        self.opt_pi.load_state_dict(optimizers["policy"])
        self.opt_v.load_state_dict(optimizers["critic"])
        if self.opt_idm is not None:
            self.opt_idm.load_state_dict(optimizers["idm"])
        if self._critic_graph_enabled:
            # ``Optimizer.load_state_dict`` installs the saved param groups wholesale. A
            # checkpoint from the eager critic loop (or from before the graph existed)
            # carries ``capturable=False`` and a float learning rate; the captured loop
            # needs the capturable fused kernel, and torch refuses to record anything
            # else. ``_sync_critic_lr`` puts its device rate back before the capture.
            for group in self.opt_v.param_groups:
                group["capturable"] = True
                group["fused"] = True
        # The step graphs are bound to optimizer state that the loads above may have moved:
        # they warm up and are recorded again on their next use.
        for graph in (self._wm_step_graph, self._pi_step_graph):
            if graph is not None:
                graph.reset()
        scale = state["value_scale"]
        self._v_mean = scale["mean"].to(self.device)
        self._v_std = scale["std"].to(self.device)
        self._v_init = bool(scale["initialized"])
        self._ema_updates = int(state["ema_updates"])
        if "priority_gradient_ema" in state:
            self._priority_gradient_ema.copy_(state["priority_gradient_ema"])
            self._priority_updates = int(state["priority_updates"])
            self._state_norm.load_state_dict(state["state_norm"])
        self._critic_fifo.clear()
        self.iteration = int(state["iteration"])
        self.wall_time = float(state["wall_time"])
        self.sim_steps = int(state["sim_steps"])
        if replay is not None:
            for key, value in replay["data"].items():
                self.buffer.data[key][: replay["size"]].copy_(value)
            self.buffer.size, self.buffer.ptr = replay["size"], replay["ptr"]
        if self.pi_avg is not None and "pi_avg_n_averaged" in state:
            self.pi_avg.n_averaged.copy_(state["pi_avg_n_averaged"])
        if "rng_state" in state:
            _restore_rng_state(state["rng_state"])

    def save(self, path: str | Path | None = None, *, optimizers: bool = True) -> Path:
        """Write the state to ``path`` (default ``checkpoint_dir/last.pt``) atomically."""
        destination = Path(path) if path is not None else self.checkpoint_dir / "last.pt"
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        torch.save(self.state_dict(optimizers=optimizers), temporary)
        temporary.replace(destination)
        return destination

    def load(self, path: str | Path) -> None:
        """Restore a full training state from a checkpoint written by :meth:`save`."""
        device = "cpu" if isinstance(self.config, JointAttentionConfig) else self.device
        self.load_state_dict(torch.load(path, map_location=device, weights_only=True))

    @staticmethod
    def _mean(values: Sequence[torch.Tensor | float]) -> float:
        """The arithmetic mean of a list of scalars (0 when empty)."""
        return float(sum(float(value) for value in values) / max(len(values), 1))

    def _accumulate_stats(self, transition: dict[str, torch.Tensor]) -> None:
        """Add one collect step's logging statistics to the device-side sums.

        Device-side counterpart of the ``self.stats`` appends: every per-step value is
        still an fp32 reduction (as the synced path computes it) that only then turns into
        float64, and the accumulator is updated on the current stream right after the
        step, so stream order pairs each value with its step. A step without an episode end
        contributes zero to ``ep_len`` and ``ep_ret_norm`` through ``torch.where`` instead
        of a host branch.
        """
        if self._dev_stats is None or self._dev_unit is None:
            raise RuntimeError("device-side statistics require stats_on_device")
        float64 = torch.float64
        one, zero = self._dev_unit[0], self._dev_unit[1]
        row = [one, (transition["r"].mean() / self.mdp.max_step_reward).to(float64)]
        row += [zero] * 5
        if self._exam_rows:
            # Per-step survival of the exam worlds: the share whose danger
            # probability stays under the termination band. These episodes
            # never hard-terminate, so this is the observable for whether
            # the exams are improving.
            rows = slice(self.env.num_envs - self._exam_rows, None)
            landing = self.codec.unflatten(transition["s1"][rows])
            danger = self.mdp.soft_termination(
                landing, self._exam_next_aux(transition, rows, landing)
            )
            row += [one, (danger < 0.5).float().mean().to(float64)]
        else:
            row += [zero, zero]
        if any(key in transition for key in _EPISODE_STAT_KEYS):
            # Episode statistics are full-width and masked (non-done rows
            # carry zero), so aggregate with the done count. Exam episodes
            # stay out of them: their only end is the clip end.
            done = transition["done"]
            term = transition.get("term")
            if term is None:
                term = torch.zeros_like(done)
            if self._exam_rows:
                done = done[: self.env.num_envs - self._exam_rows]
                term = term[: self.env.num_envs - self._exam_rows]
            done_count = done.float().sum()
            ended = done_count > 0.0
            divisor = torch.where(ended, done_count.to(float64), one)
            # ``ep_len`` / ``ep_ret_norm`` are full-width and summed uncut (as in the
            # synced path), so a step with no counted end must drop out entirely.
            # Each of the three fields is optional on its own.
            row[2:5] = [
                done_count.to(float64),
                term.float().sum().to(float64),
                ended.to(float64),
            ]
            if "ep_len" in transition:
                row[5] = torch.where(ended, transition["ep_len"].sum().to(float64) / divisor, zero)
            if "ep_ret_norm" in transition:
                row[6] = torch.where(
                    ended, transition["ep_ret_norm"].sum().to(float64) / divisor, zero
                )
        self._dev_stats.add_(torch.stack(row))

    def _read_dev_stats(self) -> dict[str, float]:
        """Read the period's collect statistics back once and reset the sums.

        The single host read of the device-side statistics (one small D2H copy per
        log period). The results follow the ``train_log.csv`` definitions: means
        over the steps of the period (unweighted for the per-step episode means;
        0.0 when no step qualified), and the terminated share of all episode ends.
        ``exam_survival`` is present only when exam worlds collected in the period.
        """
        if self._dev_stats is None:
            raise RuntimeError("device-side statistics require stats_on_device")
        sums = self._dev_stats.tolist()
        self._dev_stats.zero_()
        return self._period_from(sums)

    @staticmethod
    def _period_from(values: list[float]) -> dict[str, float]:
        """The log row's collect statistics from the period's device-side sums."""
        sums = dict(zip(_DEV_STAT_FIELDS, values, strict=True))
        stats = {
            "sim_rew": sums["r_sum"] / max(sums["steps"], 1),
            "ep_len": sums["ep_len_sum"] / max(sums["ep_steps"], 1),
            "ep_ret_norm": sums["ep_ret_sum"] / max(sums["ep_steps"], 1),
            "term_frac": sums["term_sum"] / max(sums["done_sum"], 1),
        }
        if sums["exam_steps"] > 0:
            stats["exam_survival"] = sums["exam_surv_sum"] / max(sums["exam_steps"], 1)
        return stats

    def train(
        self,
        resume: str | Path | None = None,
        *,
        run: RunConfig | None = None,
        sink: TrainingSink | None = None,
    ) -> dict[str, float | int | bool]:
        """Train for ``run.iterations`` iterations and return the summary of the last log period.

        ``resume`` restores a full checkpoint first. ``sink`` receives the reports
        (a :class:`SilentSink` by default). Checkpoints are written every
        ``run.checkpoint_every`` iterations and at the end: ``last.pt`` with the
        optimizer state and ``ckpt_<iteration>.pt`` without it.
        """
        if run is None:
            raise ValueError("train() needs a RunConfig")
        if sink is None:
            sink = SilentSink()
        if resume is not None:
            self.load(resume)
        config = self.config
        start_iteration = self.iteration
        self.stats = _empty_stats()
        if self._dev_stats is not None:
            # Device-side statistics start a fresh period as well (resume included).
            self._dev_stats.zero_()
        sink.start(
            run,
            num_envs=self.env.num_envs,
            start_iteration=start_iteration,
            wm_only_iterations=config.wm_only_iterations,
        )
        sink.on_status("Warming up...")
        try:
            # Start training as soon as the buffer holds every real/imagined window.
            required_steps = max(
                config.warmup_steps,
                self.mdp.history_length,
                config.wm_window,
                config.failure_window if config.failure_weight else 0,
            )
            if self.buffer.size < required_steps:
                self.collect(required_steps - self.buffer.size)
            percent = self.buffer.size / max(config.buffer_steps, 1) * 100
            sink.on_status(
                f"Replay buffer: {self.buffer.size:,}/{config.buffer_steps:,} steps ({percent:.0f}%)"
            )
            sink.on_warmup_done()

            train_start = time.time() - self.wall_time
            log_start = time.time()
            step_accumulator = 0.0
            aggregate: dict[str, list[torch.Tensor]] = {key: [] for key in _AGGREGATE_KEYS}
            last_metrics: dict[str, float | int] = {}
            finished_at: float | None = None

            def stage(
                metrics: tuple[torch.Tensor, ...], wm_finite: torch.Tensor, log_row: bool
            ) -> _Reads:
                """Queue the host copies of one iteration's metrics without waiting."""
                cuda = self.device.type == "cuda"
                event = torch.cuda.Event() if cuda else None

                def host(value: torch.Tensor) -> torch.Tensor:
                    """Copy a device tensor to pinned host memory without waiting."""
                    if not cuda:
                        return value.detach().clone()
                    # Pinned memory, so the copy is asynchronous and the event covers it.
                    out = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
                    out.copy_(value, non_blocking=True)
                    return out

                def host_stats(
                    values: Sequence[torch.Tensor | float],
                ) -> torch.Tensor | list[float] | None:
                    """One key's period-to-date statistics on the host: nothing, the
                    device scalars, or the Python floats of the episode statistics."""
                    if not values:
                        return None
                    if isinstance(values[0], torch.Tensor):
                        return host(
                            torch.stack(
                                [value for value in values if isinstance(value, torch.Tensor)]
                            )
                        )
                    return [float(value) for value in values]

                reads = _Reads(
                    event=event,
                    wm_finite=host(wm_finite),
                    policy_finite=host(
                        torch.stack([torch.isfinite(metric).all() for metric in metrics[2:5]])
                    ),
                    scalars=host(torch.stack(metrics)),
                    aggregate=None,
                    dev_sums=None,
                    stats=None,
                )
                if log_row:
                    # The log row averages this period: the entries so far plus this one.
                    reads.aggregate = host(
                        torch.stack(
                            [
                                (
                                    torch.cat((torch.stack(aggregate[key]), metric.reshape(1)))
                                    if aggregate[key]
                                    else metric.reshape(1)
                                )
                                for key, metric in zip(_AGGREGATE_KEYS, metrics, strict=True)
                            ]
                        )
                    )
                if self._dev_stats is not None:
                    if log_row:
                        # The collect statistics are read back once per log period; the
                        # next one starts from zeroed sums.
                        reads.dev_sums = host(self._dev_stats)
                        self._dev_stats.zero_()
                else:
                    # Period-to-date copies, every iteration: ``collect`` keeps appending to
                    # ``self.stats``, and a log period ends here, so the next one starts from an
                    # empty dict. ``r`` holds device scalars, the episode statistics Python floats.
                    reads.stats = {key: host_stats(values) for key, values in self.stats.items()}
                    if log_row:
                        self.stats = _empty_stats()
                if event is not None:
                    event.record()
                return reads

            def host_list(values: torch.Tensor | list[float] | None) -> list[float]:
                """A staged statistics value as a plain list of floats."""
                if values is None:
                    return []
                return values.tolist() if isinstance(values, torch.Tensor) else list(values)

            def finish(pending: _PendingIteration) -> None:
                """Read an iteration's staged metrics, then check, log and record it."""
                nonlocal last_metrics, log_start, finished_at
                reads = pending.reads
                if reads.event is not None:
                    # The one wait of the loop: everything staged for this iteration is on
                    # the host once its event has completed.
                    reads.event.synchronize()
                # Fail fast on divergence instead of checkpointing a diverged model.
                # ``grad_norm`` is deliberately excluded: ``no_sync`` training already
                # handles a non-finite gradient by zeroing it and stepping, so a non-finite
                # gradient is not a divergence signal on its own.
                for name, finite in zip(
                    ("wm_loss", "wm_err8"), reads.wm_finite.tolist(), strict=True
                ):
                    if not finite:
                        raise FloatingPointError(
                            f"non-finite {name} at iteration {pending.iteration}"
                        )
                for name, finite in zip(
                    ("pi_loss", "v_loss", "imag_rew"), reads.policy_finite.tolist(), strict=True
                ):
                    if not finite:
                        raise FloatingPointError(
                            f"non-finite {name} at iteration {pending.iteration}"
                        )
                (
                    wm_loss,
                    wm_error,
                    policy_loss,
                    value_loss,
                    imagined_reward,
                    grad_norm_value,
                    survival,
                ) = reads.scalars.tolist()
                now = time.time()
                self.wall_time = now - train_start
                # The host gets here once per iteration, when the GPU has finished this
                # iteration's train phase: the gap to the previous visit is the wall time
                # of one iteration (the first one is measured from its own start).
                iteration_time = now - (finished_at if finished_at is not None else pending.started)
                finished_at = now

                # Collect statistics handed to the logger; ``period`` is the closing
                # log period's row when this iteration writes one (device-side path).
                collect: dict[str, float | None] = {}
                collect_means: dict[str, float] = {}
                if self._dev_stats is not None:
                    # The collect statistics were copied out once, before the next collect
                    # was issued (see ``stage``); one point per log period.
                    if reads.dev_sums is not None:
                        collect_means = self._period_from(reads.dev_sums.tolist())
                        collect = dict(collect_means)
                else:
                    assert reads.stats is not None
                    stats = {key: host_list(values) for key, values in reads.stats.items()}
                    iter_rewards = stats["r"][pending.stats_mark :]
                    collect = {
                        "sim_rew": self._mean(iter_rewards) if iter_rewards else None,
                        "ep_len": self._mean(stats["ep_len"]) if stats["ep_len"] else None,
                        "ep_ret_norm": self._mean(stats["ep_ret"]) if stats["ep_ret"] else None,
                        "term_frac": (
                            sum(float(value) for value in stats["term"]) / total_done
                            if (total_done := sum(float(value) for value in stats["done"])) > 0
                            else None
                        ),
                        "exam_survival": (
                            self._mean(stats["exam_surv"]) if stats["exam_surv"] else None
                        ),
                    }
                    if reads.aggregate is not None:
                        collect_means = {
                            "sim_rew": self._mean(stats["r"]),
                            "ep_len": self._mean(stats["ep_len"]),
                            "ep_ret_norm": self._mean(stats["ep_ret"]),
                            "term_frac": float(
                                sum(float(value) for value in stats["term"])
                                / max(sum(float(value) for value in stats["done"]), 1)
                            ),
                        }
                period: LogPeriod | None = None
                if reads.aggregate is not None:
                    iterations_per_second = run.log_every / (now - log_start)
                    log_start = now
                    means = [self._mean(values) for values in reads.aggregate.tolist()]
                    if not collect_means:
                        # A period without any collected step statistics reports zeros.
                        collect_means = dict.fromkeys(COLLECT_STAT_NAMES, 0.0)
                    period = LogPeriod(
                        metric_means=dict(zip(METRIC_NAMES, means, strict=True)),
                        collect_means={
                            name: collect_means.get(name, 0.0) for name in COLLECT_STAT_NAMES
                        },
                        iterations_per_second=iterations_per_second,
                    )
                    last_metrics = {
                        "iteration": pending.iteration,
                        "wall_h": self.wall_time / 3600,
                        "sim_steps": pending.sim_steps,
                        **period.metric_means,
                        **period.collect_means,
                        "it_per_s": iterations_per_second,
                        "lr": pending.learning_rate,
                    }
                sink.on_iteration(
                    IterationReport(
                        iteration=pending.iteration,
                        wall_time=self.wall_time,
                        sim_steps=pending.sim_steps,
                        collect_steps=pending.collect_steps,
                        learning_rate=pending.learning_rate,
                        metrics=dict(
                            zip(
                                METRIC_NAMES,
                                (
                                    wm_loss,
                                    wm_error,
                                    policy_loss,
                                    value_loss,
                                    imagined_reward,
                                    grad_norm_value,
                                    survival,
                                ),
                                strict=True,
                            )
                        ),
                        policy_updated=pending.policy_updated,
                        collect=collect,
                        exam_fail_ema=pending.exam_fail_ema,
                        collect_time=pending.collect_time,
                        learn_time=pending.learn_time,
                        iteration_time=iteration_time,
                        period=period,
                    )
                )

            pending: _PendingIteration | None = None
            for iteration in range(start_iteration, run.iterations):
                if config.compile and iteration == start_iteration:
                    sink.on_status("Compiling world model (one-off, slow on first run)")
                exam_rows_before = self._exam_rows
                self._advance_exam_schedule(iteration)
                if self._exam_rows != exam_rows_before:
                    sink.on_status(
                        f"Exams active: {self._exam_rows}/{self.env.num_envs} worlds, "
                        f"imagination exam share {self._exam_share:.3f}"
                    )
                if self.idm is not None and iteration == self.config.idm_steps:
                    self.iteration = iteration
                    if self._collect_act_graph is not None:
                        self._collect_act_graph.reset()
                iteration_start = time.time()
                learning_rate = self.lr_at(iteration)
                self._set_learning_rates(learning_rate)
                step_accumulator += 1.0 / config.utd
                collect_steps = int(step_accumulator)
                step_accumulator -= collect_steps
                stats_mark = len(self.stats["r"])
                self.collect(collect_steps)
                train_phase_start = time.time()
                wm_loss = torch.zeros((), device=self.device)
                wm_error = torch.zeros((), device=self.device)
                # The finite verdicts stay on the device: reading each batch's metrics
                # here would drain the GPU queue after every batch and leave the GPU
                # waiting for the host. The host reads them once per iteration, from the
                # staged copies (see ``stage``). A non-finite batch cannot be masked by a
                # later finite one, because the flags are only ever cleared.
                wm_finite = torch.ones(2, dtype=torch.bool, device=self.device)
                for _ in range(config.wm_batches):
                    wm_loss, wm_error = self.wm_update()
                    wm_finite &= torch.isfinite(torch.stack((wm_loss, wm_error)))
                policy_updated = iteration >= config.wm_only_iterations
                if policy_updated:
                    (
                        policy_loss,
                        value_loss,
                        imagined_reward,
                        grad_norm,
                        survival,
                    ) = self.policy_update()
                else:
                    zero = torch.zeros((), device=self.device)
                    policy_loss = value_loss = imagined_reward = grad_norm = survival = zero
                self.iteration = iteration + 1
                # Stage this iteration's host reads right behind its train phase: nothing
                # else has been issued since, so the copies, and the event after them, only
                # wait for this train phase. The statistics the next collect would move
                # past this iteration are copied out here as well.
                metrics = (
                    wm_loss,
                    wm_error,
                    policy_loss,
                    value_loss,
                    imagined_reward,
                    grad_norm,
                    survival,
                )
                log_row = self.iteration % run.log_every == 0
                reads = stage(metrics, wm_finite, log_row)
                for key, metric in zip(_AGGREGATE_KEYS, metrics, strict=True):
                    aggregate[key].append(metric)
                if log_row:
                    aggregate = {key: [] for key in _AGGREGATE_KEYS}
                current = _PendingIteration(
                    iteration=self.iteration,
                    started=iteration_start,
                    collect_steps=collect_steps,
                    sim_steps=self.sim_steps,
                    learning_rate=learning_rate,
                    collect_time=train_phase_start - iteration_start,
                    learn_time=time.time() - train_phase_start,
                    policy_updated=policy_updated,
                    exam_fail_ema=self._exam_fail_ema,
                    reads=reads,
                    stats_mark=stats_mark,
                )
                if pending is not None:
                    # Read the previous iteration now, with this iteration's collect and
                    # train phase already queued. The wait ends when the GPU has finished
                    # the previous train phase; the GPU then runs straight on through this
                    # iteration's work while the host issues the next collect. Waiting
                    # before issuing this train phase left the GPU with an empty queue at
                    # every iteration boundary, and it then followed the host launch by
                    # launch through the eager part of the next collect.
                    finish(pending)
                    pending = None
                pending = current
                if self.iteration % run.checkpoint_every == 0 or self.iteration == run.iterations:
                    # A checkpoint holds exactly this iteration's state and is never
                    # written for a diverged one: the staged reads of this iteration are
                    # behind its train phase, so waiting for them here (and saving before
                    # the next collect moves the normalizers) keeps both properties.
                    finish(pending)
                    pending = None
                    self.save()
                    numbered = self.save(
                        self.checkpoint_dir / f"ckpt_{self.iteration:06d}.pt", optimizers=False
                    )
                    sink.on_checkpoint(numbered)

            if pending is not None:
                finish(pending)

            self.wall_time = time.time() - train_start
            sink.finish()
            # The last log period's row (means, throughput, learning rate), with the
            # final counters in place of the row's.
            return {
                **last_metrics,
                "completed": self.iteration >= run.iterations,
                "iteration": self.iteration,
                "sim_steps": self.sim_steps,
                "wall_time": self.wall_time,
            }
        finally:
            sink.close()


__all__ = [
    "ALGORITHM",
    "CHECKPOINT_FORMAT",
    "COLLECT_STAT_NAMES",
    "METRIC_NAMES",
    "SuperMimicLearner",
]
