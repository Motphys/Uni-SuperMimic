"""Training: the SuperMimic learner, what it reports to, and the pieces it trains with.

``learner`` holds :class:`SuperMimicLearner` (collection, the world-model and
policy updates, checkpoints and the ``train`` loop); ``sink`` the reporting
contract it drives; ``replay`` the device-resident replay buffer; ``graphs``
the CUDA-graph replay of fixed-shape update steps; ``logger`` the reference
sink (a Rich live panel, TensorBoard scalars and ``train_log.csv``). This
namespace re-exports them.
"""

from __future__ import annotations

from unisupermimic.runtime import AR1, Exploration, Gaussian, RunningNorm, set_lr
from unisupermimic.training.graphs import (
    CapturedUpdate,
    ReplayGuard,
    cumprod_without_host_sync,
    snapshot_tensors,
)
from unisupermimic.training.kernels import (
    clip_policy_gradients,
    critic_regression,
    imagined_step,
    policy_gradient_step,
    survival_weighted_objective,
    td_lambda,
    world_model_error,
    world_model_rollout,
)
from unisupermimic.training.learner import (
    ALGORITHM,
    CHECKPOINT_FORMAT,
    COLLECT_STAT_NAMES,
    METRIC_NAMES,
    SuperMimicLearner,
)
from unisupermimic.training.logger import TRAIN_LOG_NAME, SuperMimicLogger
from unisupermimic.training.replay import WINDOW_FIELDS, ReplayBuffer
from unisupermimic.training.sink import IterationReport, LogPeriod, SilentSink, TrainingSink

__all__ = [
    "ALGORITHM",
    "AR1",
    "CHECKPOINT_FORMAT",
    "COLLECT_STAT_NAMES",
    "CapturedUpdate",
    "Exploration",
    "Gaussian",
    "IterationReport",
    "LogPeriod",
    "METRIC_NAMES",
    "ReplayBuffer",
    "ReplayGuard",
    "RunningNorm",
    "SilentSink",
    "SuperMimicLearner",
    "SuperMimicLogger",
    "TRAIN_LOG_NAME",
    "TrainingSink",
    "WINDOW_FIELDS",
    "clip_policy_gradients",
    "critic_regression",
    "cumprod_without_host_sync",
    "imagined_step",
    "policy_gradient_step",
    "set_lr",
    "snapshot_tensors",
    "survival_weighted_objective",
    "td_lambda",
    "world_model_error",
    "world_model_rollout",
]
