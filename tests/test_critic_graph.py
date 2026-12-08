"""CUDA-graph critic training (``SuperMimicConfig.critic_update="graph"``) against the eager loop."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

import unisupermimic.training.graphs as graphs
from tests.fakes import FakeEnv, make_config, make_learner
from unisupermimic import SuperMimicLearner

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
LEARNING_RATES = (1e-3, 1e-3, 2e-4, 5e-5)


def _config_for(**overrides):
    # Isolate the critic loop: the other launch-overhead switches stay on their original
    # (eager / synced) paths whichever device the test runs on.
    values = dict(
        amp="bf16",
        critic_epochs=3,
        critic_minibatches=2,
        critic_update="graph",
        wm_graph=False,
        policy_graph=False,
        optimizer_graph=False,
        collect_graph=False,
        stats_on_device=False,
    )
    values.update(overrides)
    return replace(make_config(), **values)


def _set_lr(learner: SuperMimicLearner, learning_rate: float) -> None:
    """Set the iteration's learning rate on every optimizer, exactly like ``train()`` does."""
    learner._set_learning_rates(learning_rate)


def _update(learner: SuperMimicLearner, seed: int):
    torch.manual_seed(seed)
    return learner.policy_update()


def _assert_same_critic(expected: SuperMimicLearner, actual: SuperMimicLearner) -> None:
    for (name, reference), (other, value) in zip(
        expected.critic.state_dict().items(), actual.critic.state_dict().items(), strict=True
    ):
        assert name == other
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
    for reference, value in zip(expected._critic_params, actual._critic_params, strict=True):
        for key in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                actual.opt_v.state[value][key], expected.opt_v.state[reference][key], rtol=0, atol=0
            )


def test_invalid_critic_update_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="critic_update must be one of"):
        _config_for(critic_update="compiled")


def test_graph_critic_update_requires_cuda(tmp_path) -> None:
    # An explicit ``graph`` is a hard request; only ``auto`` follows the device.
    with pytest.raises(ValueError, match="critic_update='graph' requires a CUDA device"):
        make_learner(FakeEnv(), _config_for(critic_update="graph"), tmp_path)


def test_auto_critic_update_keeps_the_eager_loop_off_cuda(tmp_path) -> None:
    learner = make_learner(FakeEnv(), _config_for(critic_update="auto"), tmp_path)

    assert learner._critic_graph_enabled is False
    assert learner.opt_v.defaults["capturable"] is False
    learner.collect(3)
    learner.wm_update()
    learner.policy_update()

    assert learner._critic_graph_state is None
    # The eager loop leaves gradients allocated (no capture turned them into buffers).
    assert all(parameter.grad is not None for parameter in learner._critic_params)


@needs_cuda
def test_graph_critic_update_matches_eager_with_a_changing_learning_rate(tmp_path) -> None:
    eager = make_learner(
        FakeEnv(), _config_for(critic_update="eager"), tmp_path / "eager", device="cuda"
    )
    graph = make_learner(FakeEnv(), _config_for(), tmp_path / "graph", device="cuda")
    assert eager._critic_graph_enabled is False
    assert graph._critic_graph_enabled is True
    assert graph.opt_v.defaults["capturable"] is True
    for learner in (eager, graph):
        learner.collect(3)

    for iteration, learning_rate in enumerate(LEARNING_RATES):
        losses, generators = [], []
        for learner in (eager, graph):
            _set_lr(learner, learning_rate)
            losses.append(_update(learner, 1234 + iteration))
            generators.append(torch.cuda.get_rng_state().clone())
        # The permutations are drawn exactly as in the eager loop: same stream consumed.
        assert torch.equal(generators[0], generators[1])
        # The reported loss is the last minibatch's, as in eager.
        torch.testing.assert_close(losses[1][1], losses[0][1], rtol=0, atol=0)
        _assert_same_critic(eager, graph)


@needs_cuda
def test_critic_graph_over_the_rocm_node_budget_trains_like_eager(tmp_path, monkeypatch) -> None:
    # On ROCm a loop captured over the runtime's node budget is dropped and stepped from
    # Python instead (the size check is faked here). It still matches the eager loop bit for
    # bit, learning rate included, and only the first call tries to capture.
    monkeypatch.setattr(graphs, "is_rocm", lambda: True)
    monkeypatch.setattr(graphs, "rocm_graph_node_count", lambda _graph: 10**6)
    eager = make_learner(
        FakeEnv(), _config_for(critic_update="eager"), tmp_path / "eager", device="cuda"
    )
    refused = make_learner(FakeEnv(), _config_for(), tmp_path / "refused", device="cuda")
    assert refused._critic_graph_enabled is True
    for learner in (eager, refused):
        learner.collect(3)
    with pytest.warns(UserWarning, match="exceeds the ROCm budget"):
        first = _update(refused, 5)  # the capture is refused here: the update runs eagerly
    assert refused._critic_graph_state is None and refused._critic_graph_refused is True
    torch.testing.assert_close(first[1], _update(eager, 5)[1], rtol=0, atol=0)

    for iteration, learning_rate in enumerate(LEARNING_RATES):
        losses, generators = [], []
        for learner in (eager, refused):
            _set_lr(learner, learning_rate)
            losses.append(_update(learner, 1234 + iteration))
            generators.append(torch.cuda.get_rng_state().clone())
        torch.testing.assert_close(losses[1][1], losses[0][1], rtol=0, atol=0)
        _assert_same_critic(eager, refused)
        # The permutations are drawn exactly as in the eager loop: same stream consumed.
        assert torch.equal(generators[0], generators[1])


@needs_cuda
def test_graph_critic_update_tracks_the_learning_rate_after_capture(tmp_path) -> None:
    learner = make_learner(FakeEnv(), _config_for(), tmp_path, device="cuda")
    learner.collect(3)
    _set_lr(learner, 1e-3)
    _update(learner, 7)  # captures the graph at lr 1e-3
    params = learner._critic_params
    saved = [parameter.detach().clone() for parameter in params]
    saved_state = [
        {key: value.clone() for key, value in learner.opt_v.state[parameter].items()}
        for parameter in params
    ]
    generator = torch.cuda.get_rng_state().clone()

    deltas = []
    for learning_rate in (1e-3, 1e-5):
        # Rewind in place, which also checks that replays read the live storages.
        with torch.no_grad():
            for parameter, snapshot in zip(params, saved, strict=True):
                parameter.copy_(snapshot)
            for parameter, snapshot in zip(params, saved_state, strict=True):
                for key, value in learner.opt_v.state[parameter].items():
                    value.copy_(snapshot[key])
        torch.cuda.set_rng_state(generator)
        _set_lr(learner, learning_rate)
        _update(learner, 99)
        deltas.append(
            max(
                (parameter.detach() - snapshot).abs().max().item()
                for parameter, snapshot in zip(params, saved, strict=True)
            )
        )
        assert learner.opt_v.param_groups[0]["lr"] is learner._v_lr
        assert learner._v_lr.item() == pytest.approx(learning_rate, rel=1e-6)

    # Adam's step scales with lr: a frozen (captured) lr would give two equal updates.
    assert 30.0 < deltas[0] / deltas[1] < 300.0


@needs_cuda
def test_graph_replay_and_permutations_leave_the_generator_as_eager(tmp_path) -> None:
    learner = make_learner(FakeEnv(), _config_for(), tmp_path, device="cuda")
    learner.collect(3)
    _set_lr(learner, 1e-3)
    _update(learner, 3)
    count = learner.config.horizon * learner.config.pi_batch
    inputs = torch.randn(count, learner.critic.norm.mean.numel(), device="cuda")
    targets = torch.randn(count, device="cuda")

    before = torch.cuda.get_rng_state().clone()
    learner._critic_graph_state.graph.replay()
    assert torch.equal(before, torch.cuda.get_rng_state())

    torch.manual_seed(11)
    for _ in range(learner.config.critic_epochs):
        torch.randperm(count, device="cuda")
    expected = torch.cuda.get_rng_state().clone()
    torch.manual_seed(11)
    learner._critic_train_graph(inputs, targets, count)
    assert torch.equal(expected, torch.cuda.get_rng_state())


@needs_cuda
def test_graph_critic_loss_outlives_later_replays(tmp_path) -> None:
    learner = make_learner(FakeEnv(), _config_for(), tmp_path, device="cuda")
    learner.collect(3)
    _set_lr(learner, 1e-3)
    first = _update(learner, 3)[1]
    kept = first.clone()
    second = _update(learner, 4)[1]

    assert first.data_ptr() != second.data_ptr()
    assert torch.equal(first, kept)


@needs_cuda
def test_critic_graph_recaptures_when_an_extra_update_drops_gradients(tmp_path) -> None:
    learner = make_learner(FakeEnv(), _config_for(), tmp_path, device="cuda")
    learner.collect(3)
    _set_lr(learner, 1e-3)
    _update(learner, 3)
    captured = learner._critic_graph_state
    assert all(
        any(parameter.grad is tensor for tensor in captured.tensors)
        for parameter in learner._critic_params
    )

    learner.opt_v.zero_grad(set_to_none=True)
    assert all(parameter.grad is None for parameter in learner._critic_params)
    _update(learner, 4)

    assert learner._critic_graph_state is not captured
    assert all(parameter.grad is not None for parameter in learner._critic_params)


@needs_cuda
def test_graph_critic_recaptures_after_resume(tmp_path) -> None:
    source = make_learner(FakeEnv(), _config_for(), tmp_path / "source", device="cuda")
    source.collect(3)
    _set_lr(source, 1e-3)
    _update(source, 1)
    source.save()

    resumed = make_learner(FakeEnv(), _config_for(), tmp_path / "resumed", device="cuda")
    resumed.collect(3)
    _set_lr(resumed, 1e-3)
    _update(resumed, 5)  # captured against the fresh optimizer state
    captured = resumed._critic_graph_state
    resumed.load(tmp_path / "source" / "last.pt")  # swaps the optimizer state tensors
    graph_out = _update(resumed, 42)

    reference = make_learner(
        FakeEnv(), _config_for(critic_update="eager"), tmp_path / "reference", device="cuda"
    )
    reference.collect(3)
    # Both learners run one update before loading, so they start from the same state.
    _set_lr(reference, 1e-3)
    _update(reference, 5)
    reference.load(tmp_path / "source" / "last.pt")
    eager_out = _update(reference, 42)

    assert resumed._critic_graph_state is not captured
    assert torch.equal(graph_out[1], eager_out[1])
    _assert_same_critic(reference, resumed)


@needs_cuda
def test_graph_critic_resumes_from_an_eager_loop_checkpoint(tmp_path) -> None:
    # The other direction: the eager loop's checkpoint carries ``capturable=False`` and a
    # float learning rate on the saved param groups, which ``load_state_dict`` installs
    # as is. The captured loop cannot be recorded against that (torch refuses).
    source = make_learner(
        FakeEnv(), _config_for(critic_update="eager"), tmp_path / "source", device="cuda"
    )
    source.collect(3)
    _set_lr(source, 1e-3)
    _update(source, 1)
    source.save()

    resumed = make_learner(FakeEnv(), _config_for(), tmp_path / "resumed", device="cuda")
    resumed.collect(3)
    resumed.load(tmp_path / "source" / "last.pt")
    assert resumed.opt_v.param_groups[0]["capturable"] is True
    graph_out = _update(resumed, 42)

    reference = make_learner(
        FakeEnv(), _config_for(critic_update="eager"), tmp_path / "reference", device="cuda"
    )
    reference.collect(3)
    reference.load(tmp_path / "source" / "last.pt")
    eager_out = _update(reference, 42)

    assert resumed._critic_graph_state is not None
    assert torch.equal(graph_out[1], eager_out[1])
    _assert_same_critic(reference, resumed)
