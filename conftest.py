"""Session-wide test hygiene around CUDA graph captures.

A learner's graphs hold bound methods of the learner, and an environment's autoreset
graph is held the same way by its managers, so a dropped object is only reclaimed by the
cyclic collector, at an arbitrary later time. Reclaiming a CUDA graph while another capture
runs corrupts that capture (see ``SuperMimicLearner.close``), and in a test session that
runs hundreds of captures the collector does so eventually. Two rules keep the session
clean: every learner a test builds is closed once the test is over, and the garbage of the
earlier tests is collected right before a capture starts, never during one.
"""

from __future__ import annotations

import gc
from collections.abc import Iterator

import pytest
import torch

from unisupermimic.training.learner import SuperMimicLearner


@pytest.fixture(autouse=True)
def close_learners(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Close every ``SuperMimicLearner`` built during the test, once it is over."""
    built: list[SuperMimicLearner] = []
    original = SuperMimicLearner.__init__

    def tracked(self: SuperMimicLearner, *args, **kwargs) -> None:
        original(self, *args, **kwargs)
        built.append(self)

    monkeypatch.setattr(SuperMimicLearner, "__init__", tracked)
    yield
    for learner in built:
        learner.close()


@pytest.fixture(autouse=True)
def collect_before_capture(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Collect the cyclic garbage of the earlier tests before a CUDA graph capture starts."""
    if not torch.cuda.is_available():
        yield
        return
    original = torch.cuda.CUDAGraph.capture_begin

    def capture_begin(graph: torch.cuda.CUDAGraph, *args, **kwargs) -> None:
        gc.collect()
        original(graph, *args, **kwargs)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "capture_begin", capture_begin)
    yield
