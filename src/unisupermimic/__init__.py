"""SuperMimic for UniLab: one differentiable world model, trained on any task that provides the contract.

The library holds the learner (world model, imagination, critic, policy) and
its support code. A task brings a state codec, a reward and an environment that
publishes transitions; every other head has a default (see
:mod:`unisupermimic.contracts`).
Tasks, assets and training entry points live in downstream packages.

Importing ``unisupermimic`` is light: the names below resolve lazily, so
``import torch`` only happens when one of them is used.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from unisupermimic.config import RunConfig, SuperMimicConfig
    from unisupermimic.contracts.codec import (
        FloatingBaseCodec,
        FloatingBaseState,
        StateCodec,
        flatten_state,
        invariant_features,
        unflatten_state,
    )
    from unisupermimic.contracts.env import (
        ExamEnv,
        MarginExamEnv,
        SuperMimicActor,
        SuperMimicEnv,
        SuperMimicState,
    )
    from unisupermimic.contracts.mdp import MdpBase, SuperMimicMdp
    from unisupermimic.contracts.schema import TensorSpec
    from unisupermimic.inference import ActorRunner, ObservationHistory
    from unisupermimic.models.networks import (
        Critic,
        JointTokenPolicy,
        Policy,
        RunningNorm,
        WorldModel,
        mlp,
        run_mlp,
    )
    from unisupermimic.models.optim import MuonAdam
    from unisupermimic.training.graphs import (
        CapturedUpdate,
        cumprod_without_host_sync,
        snapshot_tensors,
    )
    from unisupermimic.training.learner import ALGORITHM, CHECKPOINT_FORMAT, SuperMimicLearner
    from unisupermimic.training.logger import SuperMimicLogger
    from unisupermimic.training.replay import ReplayBuffer
    from unisupermimic.training.sink import IterationReport, LogPeriod, SilentSink, TrainingSink

__version__ = "0.1.2"

_LAZY_ATTRS: dict[str, str] = {
    "ALGORITHM": "unisupermimic.training.learner",
    "ActorRunner": "unisupermimic.inference",
    "CHECKPOINT_FORMAT": "unisupermimic.training.learner",
    "CapturedUpdate": "unisupermimic.training.graphs",
    "Critic": "unisupermimic.models.networks",
    "ExamEnv": "unisupermimic.contracts.env",
    "FloatingBaseCodec": "unisupermimic.contracts.codec",
    "flatten_state": "unisupermimic.contracts.codec",
    "FloatingBaseState": "unisupermimic.contracts.codec",
    "IterationReport": "unisupermimic.training.sink",
    "LogPeriod": "unisupermimic.training.sink",
    "MarginExamEnv": "unisupermimic.contracts.env",
    "invariant_features": "unisupermimic.contracts.codec",
    "MdpBase": "unisupermimic.contracts.mdp",
    "MuonAdam": "unisupermimic.models.optim",
    "mlp": "unisupermimic.models.networks",
    "ObservationHistory": "unisupermimic.inference",
    "JointTokenPolicy": "unisupermimic.models.networks",
    "Policy": "unisupermimic.models.networks",
    "ReplayBuffer": "unisupermimic.training.replay",
    "RunConfig": "unisupermimic.config",
    "RunningNorm": "unisupermimic.models.networks",
    "SilentSink": "unisupermimic.training.sink",
    "StateCodec": "unisupermimic.contracts.codec",
    "SuperMimicActor": "unisupermimic.contracts.env",
    "SuperMimicConfig": "unisupermimic.config",
    "SuperMimicEnv": "unisupermimic.contracts.env",
    "SuperMimicLearner": "unisupermimic.training.learner",
    "SuperMimicLogger": "unisupermimic.training.logger",
    "SuperMimicMdp": "unisupermimic.contracts.mdp",
    "SuperMimicState": "unisupermimic.contracts.env",
    "TensorSpec": "unisupermimic.contracts.schema",
    "TrainingSink": "unisupermimic.training.sink",
    "unflatten_state": "unisupermimic.contracts.codec",
    "WorldModel": "unisupermimic.models.networks",
    "cumprod_without_host_sync": "unisupermimic.training.graphs",
    "run_mlp": "unisupermimic.models.networks",
    "snapshot_tensors": "unisupermimic.training.graphs",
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
    "JointTokenPolicy",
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
    "SuperMimicState",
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
