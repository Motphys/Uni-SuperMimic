"""Compatibility exports for the visual actor now shipped by ``unisupermimic``."""

from unisupermimic.models.visual import (
    DepthEncoder,
    HistoryGoalEncoder,
    MultiEncoderAE,
    VisualTaskSpec,
    build_mlp,
)

__all__ = ["DepthEncoder", "HistoryGoalEncoder", "MultiEncoderAE", "VisualTaskSpec", "build_mlp"]
