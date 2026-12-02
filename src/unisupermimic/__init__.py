"""SuperMimic for UniLab: one differentiable world model, trained on any task that provides the contract.

The library holds the learner (world model, imagination, critic, policy) and
its support code. A task brings its state codec, its differentiable MDP heads
and an environment that publishes transitions; see :mod:`unisupermimic.contracts`.
Tasks, assets and training entry points live in downstream packages.

Importing ``unisupermimic`` is light: the names below resolve lazily, so
``import torch`` only happens when one of them is used.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from unisupermimic.codec import (
        FloatingBaseCodec,
        FloatingBaseState,
        StateCodec,
        flatten_state,
        invariant_features,
        unflatten_state,
    )
    from unisupermimic.config import RunConfig, SuperMimicConfig
    from unisupermimic.contracts import (
        ExamEnv,
        MarginExamEnv,
        MdpBase,
        SuperMimicActor,
        SuperMimicEnv,
        SuperMimicMdp,
        TensorSpec,
    )
    from unisupermimic.cuda_graph import CapturedUpdate, cumprod_without_host_sync, snapshot_tensors
    from unisupermimic.learner import (
        ALGORITHM,
        CHECKPOINT_FORMAT,
        IterationReport,
        LogPeriod,
        SilentSink,
        SuperMimicLearner,
        TrainingSink,
    )
    from unisupermimic.logging import SuperMimicLogger
    from unisupermimic.networks import Critic, Policy, RunningNorm, WorldModel, mlp, run_mlp
    from unisupermimic.observation import ActorRunner, ObservationHistory
    from unisupermimic.optim import MuonAdam
    from unisupermimic.replay import ReplayBuffer

__version__ = "0.1.0"

_LAZY_ATTRS: dict[str, str] = {
    "ALGORITHM": "unisupermimic.learner",
    "ActorRunner": "unisupermimic.observation",
    "CHECKPOINT_FORMAT": "unisupermimic.learner",
    "CapturedUpdate": "unisupermimic.cuda_graph",
    "Critic": "unisupermimic.networks",
    "ExamEnv": "unisupermimic.contracts",
    "FloatingBaseCodec": "unisupermimic.codec",
    "flatten_state": "unisupermimic.codec",
    "FloatingBaseState": "unisupermimic.codec",
    "IterationReport": "unisupermimic.learner",
    "LogPeriod": "unisupermimic.learner",
    "MarginExamEnv": "unisupermimic.contracts",
    "invariant_features": "unisupermimic.codec",
    "MdpBase": "unisupermimic.contracts",
    "MuonAdam": "unisupermimic.optim",
    "mlp": "unisupermimic.networks",
    "ObservationHistory": "unisupermimic.observation",
    "Policy": "unisupermimic.networks",
    "ReplayBuffer": "unisupermimic.replay",
    "RunConfig": "unisupermimic.config",
    "RunningNorm": "unisupermimic.networks",
    "SilentSink": "unisupermimic.learner",
    "StateCodec": "unisupermimic.codec",
    "SuperMimicActor": "unisupermimic.contracts",
    "SuperMimicConfig": "unisupermimic.config",
    "SuperMimicEnv": "unisupermimic.contracts",
    "SuperMimicLearner": "unisupermimic.learner",
    "SuperMimicLogger": "unisupermimic.logging",
    "SuperMimicMdp": "unisupermimic.contracts",
    "TensorSpec": "unisupermimic.contracts",
    "TrainingSink": "unisupermimic.learner",
    "unflatten_state": "unisupermimic.codec",
    "WorldModel": "unisupermimic.networks",
    "cumprod_without_host_sync": "unisupermimic.cuda_graph",
    "run_mlp": "unisupermimic.networks",
    "snapshot_tensors": "unisupermimic.cuda_graph",
}

__all__ = [
    "__version__",
    "ALGORITHM",
    "ActorRunner",
    "CHECKPOINT_FORMAT",
    "CapturedUpdate",
    "Critic",
    "ExamEnv",
    "FloatingBaseCodec",
    "FloatingBaseState",
    "IterationReport",
    "LogPeriod",
    "MarginExamEnv",
    "MdpBase",
    "MuonAdam",
    "ObservationHistory",
    "Policy",
    "ReplayBuffer",
    "RunConfig",
    "RunningNorm",
    "SilentSink",
    "StateCodec",
    "SuperMimicActor",
    "SuperMimicConfig",
    "SuperMimicEnv",
    "SuperMimicLearner",
    "SuperMimicLogger",
    "SuperMimicMdp",
    "TensorSpec",
    "TrainingSink",
    "WorldModel",
    "cumprod_without_host_sync",
    "flatten_state",
    "invariant_features",
    "mlp",
    "run_mlp",
    "snapshot_tensors",
    "unflatten_state",
]


def __getattr__(name: str) -> Any:
    """Resolve a public name lazily: its module is imported on first use."""
    module_name = _LAZY_ATTRS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(module_name), name)


def __dir__() -> list[str]:
    """List the public names."""
    return sorted(_LAZY_ATTRS) + ["__version__"]
