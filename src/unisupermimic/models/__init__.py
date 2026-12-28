"""The networks of the SuperMimic learner and the optimizer that trains them.

``networks`` holds the running normalization, the world model, the
goal-conditioned policy and the critic; ``optim`` the mixed Muon/Adam
optimizer. This namespace re-exports both.
"""

from __future__ import annotations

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
from unisupermimic.models.visual import (
    DepthEncoder,
    HistoryGoalEncoder,
    MultiEncoderAE,
    VisualTaskSpec,
)

__all__ = [
    "Critic",
    "DepthEncoder",
    "HistoryGoalEncoder",
    "MultiEncoderAE",
    "MuonAdam",
    "JointTokenPolicy",
    "Policy",
    "RunningNorm",
    "VisualTaskSpec",
    "WorldModel",
    "mlp",
    "run_mlp",
]
