"""The launch-overhead switches default to ``auto``: on for a CUDA device, original path elsewhere.

On ROCm they take the same path as on NVIDIA CUDA, with the runtime workarounds of
``unisupermimic.training.graphs`` (see ``test_cuda_graph.py`` for those).
"""

from __future__ import annotations

import csv
from dataclasses import fields, replace

import pytest
import torch

from tests.fakes import FakeEnv, eager_config, make_config, make_learner, make_run
from unisupermimic import SuperMimicConfig, SuperMimicLearner, SuperMimicLogger
from unisupermimic.training.logger import TRAIN_LOG_NAME

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
# ``None`` / ``"auto"`` follow the device; the C++ inductor wrapper stays opt-in.
AUTO = {
    "critic_update": "auto",
    "wm_graph": None,
    "policy_graph": None,
    "optimizer_graph": None,
    "collect_graph": None,
    "stats_on_device": None,
    "inductor_cpp_wrapper": False,
}
ORIGINAL = {
    "critic_update": "eager",
    "wm_graph": False,
    "policy_graph": False,
    "optimizer_graph": False,
    "collect_graph": False,
    "stats_on_device": False,
    "inductor_cpp_wrapper": False,
}


def _assert_original_paths(learner: SuperMimicLearner) -> None:
    assert learner._critic_graph_enabled is False
    assert learner._wm_graph is None and learner._pi_graph is None
    assert learner._wm_step_graph is None and learner._pi_step_graph is None
    assert learner._collect_act_graph is None and learner._collect_post_graph is None
    assert learner._stats_on_device is False
    assert learner._dev_stats is None


def test_switch_defaults_are_auto_in_the_dataclass() -> None:
    config = SuperMimicConfig()
    assert {name: getattr(config, name) for name in AUTO} == AUTO
    assert set(AUTO) <= {field.name for field in fields(SuperMimicConfig)}
    # Forcing every switch onto its original path is a plain override.
    assert {name: getattr(eager_config(), name) for name in ORIGINAL} == ORIGINAL


def test_auto_keeps_every_original_path_off_cuda(tmp_path) -> None:
    learner = make_learner(FakeEnv(), make_config(), tmp_path)
    _assert_original_paths(learner)
    learner.collect(12)
    for _ in range(5):  # past the capture call of every graph
        learner.wm_update()
    for _ in range(4):
        learner.policy_update()
    _assert_original_paths(learner)
    assert learner._critic_graph_state is None
    # The synced statistics still fill the lists.
    assert len(learner.stats["r"]) == 12


def test_explicit_switches_need_cuda(tmp_path) -> None:
    for name, value in (
        ("wm_graph", True),
        ("policy_graph", True),
        ("optimizer_graph", True),
        ("collect_graph", True),
        ("critic_update", "graph"),
    ):
        with pytest.raises(ValueError, match=f"{name}=?.?'?{value}'? requires"):
            make_learner(FakeEnv(), replace(make_config(), **{name: value}), tmp_path / name)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_cuda)])
def test_explicit_off_keeps_the_original_paths_on_any_device(tmp_path, device) -> None:
    learner = make_learner(FakeEnv(), eager_config(), tmp_path / device, device=device)
    _assert_original_paths(learner)


@needs_cuda
def test_auto_enables_every_switch_on_cuda(tmp_path) -> None:
    learner = make_learner(FakeEnv(), make_config(), tmp_path, device="cuda")
    assert learner._cuda_graphs
    assert learner._critic_graph_enabled
    assert learner._wm_graph is not None and learner._pi_graph is not None
    assert learner._wm_step_graph is not None and learner._pi_step_graph is not None
    # FakeEnv lives on the CPU, so the learner bridges tensors to its device and the
    # collect graphs stay off (see ``test_collect_graph_...`` in test_cuda_graph.py).
    assert learner._collect_act_graph is None and learner._collect_post_graph is None
    assert learner._stats_on_device and learner._dev_stats is not None

    learner.collect(12)
    assert learner._dev_stats[0].item() == 12  # the statistics never went through the host
    assert learner.stats["r"] == []
    for _ in range(5):
        learner.wm_update()
    for _ in range(4):
        learner.policy_update()
    # Past their warm-up calls, every update replays from its CUDA graph.
    assert learner._wm_graph.replaying and learner._wm_step_graph.replaying
    assert learner._pi_graph.replaying and learner._pi_step_graph.replaying
    assert learner._critic_graph_state is not None
    learner.close()
    assert learner._wm_graph.replaying is False and learner._critic_graph_state is None


@needs_cuda
def test_optimizer_step_graph_stays_eager_without_what_it_needs(tmp_path) -> None:
    # ``auto`` applies the step graph where its prerequisites hold and leaves the other
    # step eager; an explicit request is a configuration error instead.
    config = replace(make_config(), no_sync=False)
    learner = make_learner(FakeEnv(), config, tmp_path / "synced", device="cuda")
    assert learner._wm_step_graph is not None
    assert learner._pi_step_graph is None  # a step skipped on the host is a host branch
    learner = make_learner(
        FakeEnv(), replace(make_config(), pi_opt="adam"), tmp_path / "adam", device="cuda"
    )
    assert learner._wm_step_graph is not None
    assert learner._pi_step_graph is None  # the stock Adam keeps its float learning rate
    assert learner.opt_pi.defaults["capturable"] is False

    for overrides in ({"no_sync": False}, {"wm_graph": False}, {"pi_opt": "adam"}):
        with pytest.raises(ValueError, match="optimizer_graph=True requires"):
            make_learner(
                FakeEnv(),
                replace(make_config(), optimizer_graph=True, **overrides),
                tmp_path / "-".join(overrides),
                device="cuda",
            )


@needs_cuda
def test_collect_graph_needs_its_prerequisites(tmp_path) -> None:
    # With the env on the learner's device, ``auto`` records both graphs; the second one
    # needs the device-side statistics, both need ``no_sync``; an explicit request is a
    # configuration error instead.
    learner = make_learner(FakeEnv(device="cuda"), make_config(), tmp_path / "auto", device="cuda")
    assert learner._collect_act_graph is not None and learner._collect_post_graph is not None
    learner = make_learner(
        FakeEnv(device="cuda"),
        replace(make_config(), stats_on_device=False),
        tmp_path / "synced-stats",
        device="cuda",
    )
    assert learner._collect_act_graph is not None and learner._collect_post_graph is None
    learner = make_learner(
        FakeEnv(device="cuda"),
        replace(make_config(), no_sync=False),
        tmp_path / "synced",
        device="cuda",
    )
    assert learner._collect_act_graph is None and learner._collect_post_graph is None

    for env, overrides in (
        (FakeEnv(), {}),  # bridged: the env is not on the learner's device
        (FakeEnv(device="cuda"), {"no_sync": False}),
        (FakeEnv(device="cuda"), {"stats_on_device": False}),
    ):
        with pytest.raises(ValueError, match="collect_graph=True requires"):
            make_learner(
                env,
                replace(make_config(), collect_graph=True, **overrides),
                tmp_path / "x",
                device="cuda",
            )


@needs_cuda
def test_default_training_loop_runs_on_cuda_graphs(tmp_path) -> None:
    learner = make_learner(FakeEnv(), make_config(), tmp_path, device="cuda")
    summary = learner.train(
        run=make_run(iterations=3, log_every=1, checkpoint_every=1000),
        sink=SuperMimicLogger(
            env_name="FakeEnv", num_envs=2, log_dir=tmp_path, console=False, tensorboard=False
        ),
    )
    assert summary["completed"]
    with (tmp_path / TRAIN_LOG_NAME).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["iteration"]) for row in rows] == [1, 2, 3]
