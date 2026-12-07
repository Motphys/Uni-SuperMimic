"""Configuration of the SuperMimic learner and of one training run."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Literal

import torch


@dataclass(frozen=True)
class SuperMimicConfig:
    """Algorithm and performance settings of :class:`unisupermimic.SuperMimicLearner`.

    The defaults are the ones validated for whole-body motion tracking on one
    NVIDIA GPU. Task-side quantities (state layout, goal window, observation
    history length, action dimension) belong to the task's MDP, not here.
    """

    buffer_steps: int = 1000
    utd: float = 0.4
    horizon: int = 32
    z_dim: int = 32
    wm_hidden: tuple[int, ...] = (2048, 2048, 2048)
    policy_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    critic_hidden: tuple[int, ...] = (256, 128)
    wm_window: int = 8
    wm_batches: int = 10
    wm_batch: int = 2048
    pi_batch: int = 4096
    lr: float = 4e-4
    # ``cosine`` decays from ``lr`` to 3 % of it over ``lr_decay_iters``; ``constant`` keeps it.
    lr_schedule: Literal["cosine", "constant"] = "cosine"
    lr_decay_iters: int = 250_000
    lr_anneal_start: int = 0
    lr_min: float | None = None
    pi_opt: Literal["adam", "muon"] = "muon"
    wm_opt: Literal["adam", "muon"] = "muon"
    no_sync: bool = True
    # Polyak factor of the deployed (averaged) policy; 0 disables the average and
    # checkpoints and evaluation then use the live policy.
    pi_ema: float = 0.0
    gamma: float = 0.99
    lam: float = 0.95
    critic_epochs: int = 5
    critic_minibatches: int = 4
    no_critic: bool = False
    # Normalize the critic's regression targets by a running scale of its lambda
    # returns; the bootstrap value is scaled back accordingly.
    normalize_values: bool = True
    # First-order-gradient fidelity mechanisms, all off by default. Each switch
    # is independent so the paper's leave-one-out ablations need no code path.
    activation_checkpointing: bool = False
    geometry_batch: int = 0
    median_grad_cap: float = 0.0
    factored_critic: bool = False
    critic_replay_slots: int = 1
    critic_target_tau: float = 0.0
    failure_weight: float = 0.0
    failure_gamma: float = 0.995
    failure_window: int = 16
    real_value_weight: float = 0.0
    real_value_window: int = 8
    sobolev_weight: float = 0.0
    sobolev_min_survival: float = 0.1
    sobolev_cap: int = 16_384
    error_reset_weight: float = 0.0
    prioritized_starts: bool = False
    priority_bins: int = 32
    priority_warmup: int = 100
    priority_uniform: float = 0.25
    priority_beta: float = 0.5
    idm_prior: bool = False
    idm_steps: int = 2000
    idm_lr: float = 1e-3
    idm_window: int = 192
    # Actor-only imagined failure penalty (0 disables; 3.0 is the BlinkMimic2
    # value). The critic keeps learning the plain reward.
    fail_penalty: float = 0.0
    # Collect ``warmup_steps`` transitions before the first update (at least one
    # observation history and one world-model window are always collected).
    warmup_steps: int = 0
    # Train only the world model for the first ``wm_only_iterations`` iterations.
    wm_only_iterations: int = 0
    # Gaussian noise added to the collected actions (0 disables), applied inside ``action_clip``.
    action_noise_std: float = 0.0
    # Collected actions are clamped to this magnitude; ``None`` leaves them unclamped.
    action_clip: float | None = 20.0
    # How the ``critic_epochs x critic_minibatches`` loop of ``policy_update`` runs.
    # ``eager`` steps every minibatch from Python. ``graph`` captures the whole loop
    # (forward, backward, gradient clipping, Adam step) into one CUDA graph on the
    # first use and replays it once per iteration; the math is the same eager ops on
    # static buffers, with the permutations still drawn outside the graph. ``auto``
    # (the default) picks ``graph`` on a CUDA device (NVIDIA CUDA or ROCm) and ``eager``
    # anywhere else (CPU, MPS), where CUDA graphs are not available.
    critic_update: Literal["auto", "eager", "graph"] = "auto"
    # BlinkMimic2-style exams, all off by default: ``exam_frac`` 0 disables the
    # whole mechanism and keeps the pre-exam behavior. When enabled, the last
    # ``exam_frac * num_envs`` worlds become exam worlds at iteration
    # ``exam_start_iter`` (one-time assignment, no reshuffling): their episodes
    # start on a clip's first frame, run to the clip end without early
    # termination, and are collected with the EMA policy. The share of policy-
    # update imagination starts drawn from those rows' transitions ramps
    # linearly from ``exam_frac`` to ``exam_share_ramp`` over ``exam_ramp_iters``
    # iterations (0 disables the ramp). Needs an environment with the
    # :class:`unisupermimic.contracts.ExamEnv` hooks.
    exam_start_iter: int = 0
    exam_frac: float = 0.0
    exam_share_ramp: float = 0.0
    exam_ramp_iters: int = 2500
    # Exams-v2 margin mode, off by default (requires ``exam_frac`` > 0). When on,
    # the environment keeps per-clip EMA failure statistics (``fail_ema`` decay,
    # BlinkMimic2 uses 0.7) and re-selects the exam clips every
    # ``exam_clip_window`` iterations by margin priority (the per-clip EMA failure
    # rate closest to 1 first). ``frontier_frac`` of the practice resets then start
    # inside a failed clip's frontier window. Needs the
    # :class:`unisupermimic.contracts.MarginExamEnv` hooks.
    exam_margin: bool = False
    exam_clip_window: int = 250
    frontier_frac: float = 0.5
    fail_ema: float = 0.7
    amp: Literal["none", "bf16"] = "bf16"
    compile: bool = True
    # Host launch-overhead reductions. None of them changes the update math. The
    # tri-state switches read ``None`` (the default) as "on for a CUDA device (NVIDIA
    # CUDA or ROCm), off anywhere else"; ``True`` requires a CUDA device and ``False``
    # forces the original path. The training loop is launch-bound on fast GPUs, so by
    # default the host work is moved out of the way wherever the device supports it.
    # On ROCm the graphs run with the runtime workarounds of ``unisupermimic.training.graphs``,
    # and a graph over its node budget stays eager there.
    # ``wm_graph`` / ``policy_graph`` replay the gradient step of ``wm_update`` / of
    # the policy in ``policy_update`` (imagination rollout + objective + backward) from
    # an explicit CUDA graph with persistent input buffers. Gradient clipping and the
    # optimizer step stay eager unless ``optimizer_graph`` replays them too.
    wm_graph: bool | None = None
    policy_graph: bool | None = None
    # ``optimizer_graph`` replays the optimizer step that follows each gradient graph
    # as well: ``wm_update``'s gradient clipping and step, and the policy's clipping,
    # step and EMA. The learning rate then lives in device tensors and the step is
    # the stock one bit for bit. It needs the gradient graph of the same update (the
    # gradients have to stay at the address the step was recorded with) and, for the
    # policy, ``no_sync`` (a step skipped on the host is a host branch); wherever
    # those are missing that step stays eager.
    optimizer_graph: bool | None = None
    # ``collect_graph`` replays the learner's own work around each env step of ``collect``
    # as well: before the step the observation, history, goal, policy normalizers and
    # policy forward; after it the world-model normalizer updates and the statistics.
    # ``env.step`` itself is untouched. It needs ``no_sync`` (the normalizers' freeze test
    # would otherwise be a host read), the device-side statistics for the second graph,
    # and the env on the learner's device.
    collect_graph: bool | None = None
    # ``stats_on_device`` keeps the collect-side logging statistics (sim_rew, ep_len,
    # ep_ret_norm, term_frac, exam survival) on the device: the synced path's one
    # ``float(done.sum())`` per collect step (plus two more when an episode ends)
    # stalls the host until the env pipeline has drained. On, the statistics accumulate
    # in float64 on the device and are read back once per ``RunConfig.log_every`` period;
    # the period means replace the per-iteration values in the reports.
    stats_on_device: bool | None = None
    # ``inductor_cpp_wrapper`` makes torch.compile emit its wrapper code in C++ instead
    # of Python, so the Triton kernels of the compiled forward/backward are launched
    # without going through the Python launcher. Opt-in (a process-wide torch setting):
    # it costs a slow C++ compile on every cold cache, and with the graphs above the gain
    # is small on a fast host.
    inductor_cpp_wrapper: bool = False

    def __post_init__(self) -> None:
        """Validate every setting; raise ``ValueError`` on an impossible one."""
        for name, allowed in (
            ("amp", ("none", "bf16")),
            ("pi_opt", ("adam", "muon")),
            ("wm_opt", ("adam", "muon")),
            ("lr_schedule", ("cosine", "constant")),
            ("critic_update", ("auto", "eager", "graph")),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        positive_ints = (
            "buffer_steps",
            "horizon",
            "z_dim",
            "wm_window",
            "wm_batches",
            "wm_batch",
            "pi_batch",
            "critic_epochs",
            "critic_minibatches",
            "lr_decay_iters",
            "critic_replay_slots",
            "failure_window",
            "real_value_window",
            "sobolev_cap",
            "priority_bins",
            "idm_steps",
            "idm_window",
        )
        for name in positive_ints:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
        non_negative_ints = (
            "warmup_steps",
            "wm_only_iterations",
            "exam_start_iter",
            "lr_anneal_start",
            "priority_warmup",
            "geometry_batch",
        )
        for name in non_negative_ints:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int, got {value!r}")
        if self.utd <= 0:
            raise ValueError("utd must be positive")
        if self.lr_anneal_start >= self.lr_decay_iters:
            raise ValueError("lr_anneal_start must be smaller than lr_decay_iters")
        if self.lr_min is not None and not 0.0 < self.lr_min <= self.lr:
            raise ValueError("lr_min must be in (0, lr]")
        if self.median_grad_cap < 0.0:
            raise ValueError("median_grad_cap must be non-negative")
        if not 0.0 <= self.critic_target_tau <= 1.0:
            raise ValueError("critic_target_tau must be in [0, 1]")
        if not 0.0 < self.failure_gamma < 1.0:
            raise ValueError("failure_gamma must be in (0, 1)")
        for name in ("failure_weight", "real_value_weight", "sobolev_weight"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if not 0.0 <= self.sobolev_min_survival <= 1.0:
            raise ValueError("sobolev_min_survival must be in [0, 1]")
        if not 0.0 <= self.error_reset_weight <= 1.0:
            raise ValueError("error_reset_weight must be in [0, 1]")
        if not 0.0 <= self.priority_uniform <= 1.0 or not 0.0 <= self.priority_beta <= 1.0:
            raise ValueError("priority_uniform and priority_beta must be in [0, 1]")
        if self.idm_lr <= 0.0:
            raise ValueError("idm_lr must be positive")
        if (
            self.failure_weight or self.real_value_weight or self.critic_target_tau
        ) and not self.factored_critic:
            raise ValueError("real/failure critic training requires factored_critic=True")
        if self.sobolev_weight and self.no_critic:
            raise ValueError("sobolev_weight requires the critic")
        if not 0.0 <= self.pi_ema < 1.0:
            raise ValueError(f"pi_ema must be in [0, 1), got {self.pi_ema}")
        if self.action_noise_std < 0.0:
            raise ValueError(f"action_noise_std must be non-negative, got {self.action_noise_std}")
        if self.action_clip is not None and self.action_clip <= 0:
            raise ValueError(f"action_clip must be positive or None, got {self.action_clip}")
        for name in ("wm_hidden", "policy_hidden", "critic_hidden"):
            value = tuple(getattr(self, name))
            if not value or any(
                isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 for dim in value
            ):
                raise ValueError(f"{name} must be a non-empty tuple of positive ints, got {value}")
        if self.exam_frac > 0.0:
            if self.pi_ema <= 0.0:
                raise ValueError(
                    "SuperMimic exams require pi_ema > 0: exam worlds act with the EMA policy"
                )
            if not 0.0 < self.exam_frac < 1.0:
                raise ValueError(
                    f"exam_frac must be in (0, 1) when exams are enabled, got {self.exam_frac}"
                )
            if not 0.0 <= self.exam_share_ramp < 1.0:
                raise ValueError(f"exam_share_ramp must be in [0, 1), got {self.exam_share_ramp}")
            if self.exam_share_ramp > 0.0 and self.exam_ramp_iters <= 0:
                raise ValueError(
                    f"exam_ramp_iters must be positive when exam_share_ramp is set, "
                    f"got {self.exam_ramp_iters}"
                )
        if self.exam_margin:
            if self.exam_frac <= 0.0:
                raise ValueError(
                    "SuperMimic exam_margin requires exam_frac > 0: margin mode "
                    "selects the exam worlds' clips"
                )
            if not 0.0 <= self.frontier_frac <= 1.0:
                raise ValueError(f"frontier_frac must be in [0, 1], got {self.frontier_frac}")
            if not 0.0 <= self.fail_ema < 1.0:
                raise ValueError(f"fail_ema must be in [0, 1), got {self.fail_ema}")
            if (
                isinstance(self.exam_clip_window, bool)
                or not isinstance(self.exam_clip_window, int)
                or self.exam_clip_window <= 0
            ):
                raise ValueError(f"exam_clip_window must be positive, got {self.exam_clip_window}")

    @property
    def amp_dtype(self) -> torch.dtype | None:
        """The autocast dtype of the networks, or ``None`` for fp32."""
        return torch.bfloat16 if self.amp == "bf16" else None

    @classmethod
    def shape_fields(cls) -> tuple[str, ...]:
        """Fields that change the policy I/O or a network shape (checkpoint compatibility)."""
        wanted = (
            "z_dim",
            "wm_hidden",
            "policy_hidden",
            "critic_hidden",
            "factored_critic",
            "wm_window",
            "horizon",
            "amp",
        )
        declared = {field.name for field in fields(cls)}
        return tuple(name for name in wanted if name in declared)


@dataclass(frozen=True)
class RunConfig:
    """Loop controls of one training run, independent of the algorithm."""

    iterations: int
    log_every: int = 50
    checkpoint_every: int = 2000

    def __post_init__(self) -> None:
        """Validate the loop controls."""
        if self.iterations <= 0:
            raise ValueError(f"iterations must be positive, got {self.iterations}")
        if self.log_every <= 0:
            raise ValueError(f"log_every must be positive, got {self.log_every}")
        if self.checkpoint_every <= 0:
            raise ValueError(f"checkpoint_every must be positive, got {self.checkpoint_every}")


__all__ = ["RunConfig", "SuperMimicConfig"]
