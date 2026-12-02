"""Training: the SuperMimic learner, what it reports to, and the pieces it trains with.

``learner`` holds :class:`SuperMimicLearner` (collection, the world-model and
policy updates, checkpoints and the ``train`` loop); ``sink`` the reporting
contract it drives; ``replay`` the device-resident replay buffer; ``graphs``
the CUDA-graph replay of fixed-shape update steps; ``logger`` the reference
sink (a Rich live panel, TensorBoard scalars and ``train_log.csv``). This
namespace re-exports them.
"""

from __future__ import annotations

from unisupermimic.training.graphs import (
    CapturedUpdate,
    cumprod_without_host_sync,
    snapshot_tensors,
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
    "CHECKPOINT_FORMAT",
    "COLLECT_STAT_NAMES",
    "CapturedUpdate",
    "IterationReport",
    "LogPeriod",
    "METRIC_NAMES",
    "ReplayBuffer",
    "SilentSink",
    "SuperMimicLearner",
    "SuperMimicLogger",
    "TRAIN_LOG_NAME",
    "TrainingSink",
    "WINDOW_FIELDS",
    "cumprod_without_host_sync",
    "snapshot_tensors",
]
