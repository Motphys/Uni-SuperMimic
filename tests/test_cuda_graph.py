"""Explicit CUDA-graph replay of the SuperMimic training-loop steps."""

from __future__ import annotations

import gc
import warnings
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import unisupermimic.training.graphs as graphs
from tests.fakes import (
    STATE_KEY,
    TRANSITION_KEY,
    ExamFakeEnv,
    FakeEnv,
    FakeMdp,
    FakeState,
    eager_config,
    make_learner,
    make_run,
)
from unisupermimic import CapturedUpdate, SuperMimicLearner, cumprod_without_host_sync

SEED = 0
_CAPTURE_BEGIN = torch.cuda.CUDAGraph.capture_begin


def _eager(**overrides):
    """``make_config()`` with every launch-overhead switch forced onto its original path."""
    return eager_config(**overrides)


@pytest.mark.parametrize("previous", [False, True])
def test_stale_capture_stream_override_restores_global_setting(monkeypatch, previous) -> None:
    enabled = previous

    def set_override(value: bool) -> None:
        nonlocal enabled
        enabled = value

    monkeypatch.setattr(
        torch.autograd.graph, "set_override_stale_capture_stream", set_override, raising=False
    )
    monkeypatch.setattr(torch._C, "_override_stale_capture_stream", lambda: enabled, raising=False)
    with pytest.raises(RuntimeError, match="stop"):
        with graphs._override_stale_capture_stream():
            assert enabled is True
            raise RuntimeError("stop")
    assert enabled is previous


def test_stale_capture_stream_override_is_optional(monkeypatch) -> None:
    monkeypatch.delattr(torch.autograd.graph, "set_override_stale_capture_stream", raising=False)
    with graphs._override_stale_capture_stream():
        pass


def test_launch_overhead_switches_require_cuda_graphs(tmp_path) -> None:
    for switch in ("wm_graph", "policy_graph"):
        with pytest.raises(ValueError, match="requires a CUDA-graph capable device"):
            make_learner(FakeEnv(), _eager(**{switch: True}), tmp_path / switch)
    with pytest.raises(ValueError, match="inductor_cpp_wrapper=True requires a CUDA device"):
        make_learner(FakeEnv(), _eager(inductor_cpp_wrapper=True), tmp_path / "cpp")
    # ``auto`` (the default) keeps the eager path off a CUDA device: nothing is captured.
    learner = make_learner(FakeEnv(), _eager(), tmp_path / "auto")
    assert learner._wm_graph is None
    assert learner._pi_graph is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_captured_update_draws_fresh_noise_and_keeps_the_eager_rng_sequence() -> None:
    def body(inputs: dict) -> torch.Tensor:
        return inputs["x"] + torch.rand_like(inputs["x"])

    captured = CapturedUpdate(warmup=1)
    inputs = {"x": torch.full((4096,), 2.0, device="cuda")}
    captured.step(body, inputs)  # eager warmup
    captured.step(body, inputs)  # capture, then the real (rewound) replay
    assert captured.replaying

    state = torch.cuda.get_rng_state()
    first = captured.step(body, inputs).clone()
    second = captured.step(body, inputs).clone()
    after_graph = torch.rand(4096, device="cuda")

    # Every replay draws new numbers ...
    assert not torch.equal(first, second)
    # ... and they are the numbers the eager sequence would have drawn, without
    # silently changing how much of the stream the graph consumes.
    torch.cuda.set_rng_state(state)
    eager_first = body(inputs)
    eager_second = body(inputs)
    after_eager = torch.rand(4096, device="cuda")
    torch.testing.assert_close(first, eager_first, rtol=0, atol=0)
    torch.testing.assert_close(second, eager_second, rtol=0, atol=0)
    torch.testing.assert_close(after_graph, after_eager, rtol=0, atol=0)

    with pytest.raises(ValueError, match="changed shape or dtype"):
        captured.step(body, {"x": torch.zeros(8, device="cuda")})
    with pytest.raises(ValueError, match="cannot switch bodies"):
        captured.step(lambda inputs: inputs["x"], inputs)
    with pytest.raises(ValueError, match="warmup must be positive"):
        CapturedUpdate(warmup=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("retention", ["cycle", "cache"])
def test_captured_update_handles_a_warmup_graph_that_outlives_outputs(
    monkeypatch, retention
) -> None:
    if retention == "cache" and not hasattr(
        torch.autograd.graph, "set_override_stale_capture_stream"
    ):
        pytest.skip("requires PyTorch's stale capture-stream override")
    monkeypatch.setattr(torch.cuda.CUDAGraph, "capture_begin", _CAPTURE_BEGIN)

    class Holder:
        pass

    torch.manual_seed(0)
    module = torch.nn.Linear(256, 64).cuda()
    cached_losses = []

    def body(inputs: dict) -> torch.Tensor:
        loss = module(inputs["x"]).square().mean()
        loss.backward()
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.add_(parameter.grad, alpha=-1e-3)
        module.zero_grad(set_to_none=True)
        if retention == "cycle":
            holder = Holder()
            holder.self, holder.loss = holder, loss
        else:
            cached_losses.append(loss)
        return loss.detach()

    captured = CapturedUpdate(
        warmup=3, snapshot=lambda: graphs.snapshot_tensors(list(module.parameters()))
    )
    inputs = {"x": torch.randn(4096, 256, device="cuda")}
    collector_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(captured.warmup + 1):
            captured.step(body, inputs)
        assert captured.replaying

        reference = module.state_dict()
        reference = {name: value.detach().clone() for name, value in reference.items()}
        for _ in range(3):
            captured.step(body, inputs)
        replayed = module.state_dict()
        replayed = {name: value.detach().clone() for name, value in replayed.items()}
        module.load_state_dict(reference)
        for _ in range(3):
            body(inputs)
        for name, value in module.state_dict().items():
            torch.testing.assert_close(replayed[name], value, rtol=0, atol=0)
    finally:
        if collector_was_enabled:
            gc.enable()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("compile", "amp", "muon"),
    [(False, "none", False), (True, "bf16", True)],
)
def test_wm_update_graph_matches_eager_gradients_parameters_and_metrics(
    tmp_path, compile, amp, muon
) -> None:
    cfg = _eager(compile=compile, amp=amp, pi_opt="muon" if muon else "adam")
    eager = make_learner(FakeEnv(), cfg, tmp_path / "eager", device="cuda")
    graph = make_learner(FakeEnv(), replace(cfg, wm_graph=True), tmp_path / "graph", device="cuda")
    for learner in (eager, graph):
        learner.collect(12)
    assert not graph._wm_graph.replaying

    worst = 0.0
    for step in range(7):  # 3 eager warmups, the capture call, then pure replays
        state = torch.cuda.get_rng_state()
        eager_metrics = eager.wm_update()
        torch.cuda.set_rng_state(state)
        graph_metrics = graph.wm_update()
        assert graph._wm_graph.replaying == (step >= 3)
        for expected, actual in zip(eager_metrics, graph_metrics, strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        for parameter, reference in zip(graph.wm.parameters(), eager.wm.parameters(), strict=True):
            assert parameter.grad is not None and reference.grad is not None
            torch.testing.assert_close(parameter.grad, reference.grad, rtol=1e-3, atol=1e-5)
            torch.testing.assert_close(parameter, reference, rtol=1e-4, atol=1e-6)
            worst = max(
                worst,
                (parameter - reference).abs().max().item()
                / reference.abs().max().clamp(min=1e-12).item(),
            )
    assert worst < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_wm_update_graph_outputs_are_private_and_gradients_keep_their_address(
    tmp_path,
) -> None:
    learner = make_learner(FakeEnv(), _eager(wm_graph=True), tmp_path / "graph", device="cuda")
    learner.collect(12)
    for _ in range(4):
        learner.wm_update()
    assert learner._wm_graph.replaying
    addresses = [parameter.grad.data_ptr() for parameter in learner.wm.parameters()]

    # Metrics that the training loop keeps across iterations must not alias the
    # graph's buffers, which the next replay overwrites.
    held = learner.wm_update()
    snapshot = [metric.clone() for metric in held]
    learner.wm_update()
    learner.wm_update()
    for metric, saved in zip(held, snapshot, strict=True):
        torch.testing.assert_close(metric, saved, rtol=0, atol=0)
    # The optimizer (outside the graph) keeps reading the same gradient storage.
    assert addresses == [parameter.grad.data_ptr() for parameter in learner.wm.parameters()]


class _GraphCheckMdp(FakeMdp):
    """FakeMdp as the real MDP behaves where the policy graph is sensitive.

    ``soft_termination`` depends on the state, so the survival ``cumprod`` is on the
    backward path (the plain ``FakeMdp`` returns constants, which would hide it), and
    ``add_noise`` optionally draws the real MDP's uniform observation noise, accumulated
    on-device so it also works inside a captured graph: ``first`` is overwritten in
    place by every update.
    """

    noise = None

    def soft_termination(self, state, aux: dict[str, torch.Tensor]) -> torch.Tensor:
        del aux
        return torch.sigmoid(2 * state[0][..., 0])

    def to(self, device: str | torch.device) -> _GraphCheckMdp:
        device = torch.device(device)
        self.sum = torch.zeros((), device=device)
        self.square_sum = torch.zeros((), device=device)
        self.count = torch.zeros((), device=device)
        self.first = torch.zeros((), device=device)
        self.moved_to = device
        return self

    def add_noise(self, obs: torch.Tensor) -> torch.Tensor:
        if self.noise is None:
            return obs
        unit = 2 * torch.rand_like(obs) - 1
        self.sum.add_(unit.sum())
        self.square_sum.add_(unit.square().sum())
        self.count.add_(unit.numel())
        self.first.copy_(unit.reshape(-1)[0])
        return obs + unit * self.noise


class _GraphReuseMdp(_GraphCheckMdp):
    reward_per_step = True
    critic_features_per_step = True

    def wm_features(self, state, action, normalized_context, aux):
        features = super().wm_features(state, action, normalized_context, aux)
        self._last_critic_features = self.critic_features(state, aux, normalized_context)
        return features

    @property
    def last_critic_features(self):
        return self._last_critic_features


def _policy_pair(tmp_path, noise: bool, mdp_type=_GraphCheckMdp, **overrides):
    """Eager and policy-graph learners with the same seed and MDP."""
    cfg = _eager(pi_batch=64, horizon=4, **overrides)
    learners = []
    for name, policy_graph in (("eager", False), ("graph", True)):
        env = FakeEnv()
        env.mdp = mdp_type()
        env.mdp.noise = 0.05 if noise else None
        learner = make_learner(
            env, replace(cfg, policy_graph=policy_graph), tmp_path / name, device="cuda"
        )
        learner.collect(12)
        learners.append(learner)
    return learners


def _noise_statistics(learner: SuperMimicLearner) -> tuple[float, float]:
    mdp = learner.mdp
    mean = (mdp.sum / mdp.count).item()
    return mean, (mdp.square_sum / mdp.count - mean**2).sqrt().item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("zeros", ["none", "middle", "first", "last", "two", "all"])
def test_cumprod_without_host_sync_matches_autograd_and_captures(zeros) -> None:
    torch.manual_seed(0)
    steps, batch = 12, 4096
    values = torch.rand(steps, batch, device="cuda") * 1.5 + 0.25
    upstream = torch.randn(steps, batch, device="cuda") * (
        torch.rand(steps, batch, device="cuda") > 0.3
    )
    columns = torch.arange(batch, device="cuda")[::2]
    if zeros != "none":
        values[{"middle": 5, "first": 0, "last": steps - 1, "two": 3, "all": 0}[zeros], columns] = 0
        if zeros == "two":
            values[8, columns[::2]] = 0
        if zeros == "all":
            values[:, columns] = 0

    reference = values.clone().requires_grad_(True)
    (torch.cumprod(reference, 0) * upstream).sum().backward()
    actual = values.clone().requires_grad_(True)
    loss = (cumprod_without_host_sync(actual) * upstream).sum()
    loss.backward()
    tolerance = {"rtol": 0, "atol": 0} if zeros == "none" else {"rtol": 1e-5, "atol": 1e-6}
    torch.testing.assert_close(actual.grad, reference.grad, **tolerance)

    # The backward itself has to be replayable (ATen's cannot be captured). Capture on a
    # fresh autograd graph: capturing one that already ran on the default stream is
    # rejected, and the capture run itself writes the gradients once.
    del loss, actual
    replayed = values.clone().requires_grad_(True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        (cumprod_without_host_sync(replayed) * upstream).sum().backward()
    replayed.grad.zero_()
    graph.replay()
    torch.testing.assert_close(replayed.grad, reference.grad, **tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("compile", "amp", "muon"), [(False, "none", False), (True, "bf16", True)])
def test_policy_update_graph_matches_eager_without_noise(tmp_path, compile, amp, muon) -> None:
    optimizer = "muon" if muon else "adam"
    eager, graph = _policy_pair(
        tmp_path,
        noise=False,
        compile=compile,
        amp=amp,
        pi_opt=optimizer,
        wm_opt=optimizer,
        pi_ema=0.995,
    )
    assert not graph._pi_graph.replaying
    for step in range(7):  # 3 eager warmups, the capture call, then pure replays
        state = torch.cuda.get_rng_state()
        expected = eager.policy_update()
        torch.cuda.set_rng_state(state)
        actual = graph.policy_update()
        assert graph._pi_graph.replaying == (step >= 3)
        for reference, value in zip(expected, actual, strict=True):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
        for parameter, reference in zip(
            graph.actor_module.parameters(), eager.actor_module.parameters(), strict=True
        ):
            assert parameter.grad is not None and reference.grad is not None
            torch.testing.assert_close(parameter.grad, reference.grad, rtol=0, atol=0)
        for name in ("actor_module", "pi_avg", "critic", "wm"):
            for value, reference in zip(
                getattr(graph, name).state_dict().values(),
                getattr(eager, name).state_dict().values(),
                strict=True,
            ):
                torch.testing.assert_close(value, reference, rtol=0, atol=0)
        for name in ("_v_mean", "_v_std"):
            torch.testing.assert_close(getattr(graph, name), getattr(eager, name), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("compile", [False, True])
def test_policy_graph_replays_per_step_critic_feature_cache(tmp_path, compile: bool) -> None:
    eager, graph = _policy_pair(
        tmp_path,
        noise=False,
        mdp_type=_GraphReuseMdp,
        compile=compile,
        imag_checkpoint=True,
        pi_opt="adam",
    )
    for step in range(6):
        state = torch.cuda.get_rng_state()
        expected = eager.policy_update()
        torch.cuda.set_rng_state(state)
        actual = graph.policy_update()
        assert graph._pi_graph.replaying == (step >= 3)
        for reference, value in zip(expected, actual, strict=True):
            torch.testing.assert_close(value, reference, rtol=1e-5, atol=1e-6)
        assert eager._critic_step_inputs is not None and graph._critic_step_inputs is not None
        torch.testing.assert_close(
            torch.stack(graph._critic_step_inputs),
            torch.stack(eager._critic_step_inputs),
            rtol=1e-5,
            atol=1e-6,
        )
        for value, reference in zip(
            graph.critic.state_dict().values(), eager.critic.state_dict().values(), strict=True
        ):
            torch.testing.assert_close(value, reference, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_policy_update_graph_draws_fresh_noise_with_eager_statistics(tmp_path) -> None:
    eager, graph = _policy_pair(tmp_path, noise=True)
    firsts = []
    for _ in range(8):
        for learner in (eager, graph):
            learner.policy_update()
        if graph._pi_graph.replaying:
            firsts.append(graph.mdp.first.clone())
    assert len(firsts) == 5
    # Never frozen ...
    assert any(not torch.equal(first, firsts[0]) for first in firsts[1:])
    # ... and the same distribution as eager: uniform on [-1, 1] has std 1 / sqrt(3).
    # Both learners run their own stream, so the two estimates are independent draws.
    eager_mean, eager_std = _noise_statistics(eager)
    graph_mean, graph_std = _noise_statistics(graph)
    assert abs(eager_mean) < 0.02 and abs(graph_mean) < 0.02
    assert abs(eager_std - 0.57735) < 0.01 and abs(graph_std - 0.57735) < 0.01
    assert abs(graph_mean - eager_mean) < 0.025
    assert abs(graph_std - eager_std) < 0.012


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_policy_update_graph_keeps_the_off_graph_rng_sequence(tmp_path) -> None:
    eager, graph = _policy_pair(tmp_path, noise=True)
    compared = 0
    for _ in range(8):
        # The same start: whatever the noisy update consumes inside the graph, the
        # draws after it (sampling, resets) must go on where eager would have.
        state = torch.cuda.get_rng_state()
        eager.policy_update()
        after_eager = torch.rand(16, device="cuda")
        torch.cuda.set_rng_state(state)
        graph.policy_update()
        after_graph = torch.rand(16, device="cuda")
        if graph._pi_graph.replaying:
            compared += 1
            # The first in-graph draw is the one eager makes from the same state, so the
            # replayed update is the eager update, noise included.
            torch.testing.assert_close(graph.mdp.first, eager.mdp.first, rtol=0, atol=0)
            torch.testing.assert_close(after_graph, after_eager, rtol=0, atol=0)
    assert compared == 5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_policy_update_graph_outputs_outlive_the_next_replay(tmp_path) -> None:
    _, graph = _policy_pair(tmp_path, noise=False)
    for _ in range(4):
        graph.policy_update()
    assert graph._pi_graph.replaying
    addresses = [p.grad.data_ptr() for p in graph.actor_module.parameters()]

    held = graph.policy_update()
    snapshot = [metric.clone() for metric in held]
    graph.policy_update()
    graph.policy_update()
    for metric, saved in zip(held, snapshot, strict=True):
        torch.testing.assert_close(metric, saved, rtol=0, atol=0)
    # The eager clip and optimizer keep reading the gradients the graph writes to.
    assert addresses == [p.grad.data_ptr() for p in graph.actor_module.parameters()]


def _step_pair(tmp_path, **overrides):
    """Learners that differ only in ``optimizer_graph``.

    ``optimizer_graph`` replays what follows the gradient graphs, so the eager side keeps
    those graphs too: both then receive bit-identical gradients and any difference after
    a step is the step's.
    """
    values = dict(pi_batch=64, horizon=4, pi_opt="muon", wm_opt="muon", pi_ema=0.995)
    values.update(overrides)
    cfg = _eager(wm_graph=True, policy_graph=True, **values)
    learners = []
    for name, optimizer_graph in (("eager", False), ("graph", True)):
        learner = make_learner(
            FakeEnv(), replace(cfg, optimizer_graph=optimizer_graph), tmp_path / name, device="cuda"
        )
        learner.collect(12)
        learners.append(learner)
    return learners


def _on_the_same_draws(update, *learners):
    """``update(learner)`` for each learner from the same CUDA RNG state.

    The updates sample replay windows and imagination starts; without the reset the
    second learner would train on other draws and the comparison would be about those.
    """
    results = []
    for learner in learners:
        state = torch.cuda.get_rng_state()
        results.append(update(learner))
        torch.cuda.set_rng_state(state)
    return results


def _assert_same_step_state(expected: SuperMimicLearner, actual: SuperMimicLearner) -> None:
    """Parameters, EMA, gradients and optimizer state, bit for bit."""
    for name in ("wm", "actor_module", "pi_avg", "critic"):
        for reference, value in zip(
            getattr(expected, name).state_dict().values(),
            getattr(actual, name).state_dict().values(),
            strict=True,
        ):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
    for name in ("wm", "actor_module"):
        for reference, value in zip(
            getattr(expected, name).parameters(), getattr(actual, name).parameters(), strict=True
        ):
            assert (reference.grad is None) == (value.grad is None)
            if reference.grad is not None:
                torch.testing.assert_close(value.grad, reference.grad, rtol=0, atol=0)
    for name in ("opt_wm", "opt_pi"):
        reference_optimizer, value_optimizer = getattr(expected, name), getattr(actual, name)
        for reference, value in zip(
            reference_optimizer.momentum, value_optimizer.momentum, strict=True
        ):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
        reference_states = reference_optimizer.adam.state
        value_states = value_optimizer.adam.state
        assert len(reference_states) == len(value_states)
        for (_, reference_state), (_, value_state) in zip(
            reference_states.items(), value_states.items(), strict=True
        ):
            assert reference_state.keys() == value_state.keys()
            for key in reference_state:
                torch.testing.assert_close(value_state[key], reference_state[key], rtol=0, atol=0)
    assert expected._ema_updates == actual._ema_updates


def _assert_reads_the_iteration_rate(
    learner: SuperMimicLearner, opt_wm_rate: float, opt_pi_rate: float
) -> None:
    """The device rates the step graphs read carry the iteration's learning rate."""
    for optimizer, rate in ((learner.opt_wm, opt_wm_rate), (learner.opt_pi, opt_pi_rate)):
        muon_lr, adam_lr = optimizer.learning_rates
        assert muon_lr.dtype == torch.float64 and muon_lr.item() == rate
        assert adam_lr.dtype == torch.float32 and adam_lr.item() == pytest.approx(rate)
        assert optimizer.param_groups[0]["lr"] is muon_lr
        assert optimizer.adam.param_groups[0]["lr"] is adam_lr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_optimizer_step_graph_matches_the_eager_step_bitwise(tmp_path) -> None:
    eager, graph = _step_pair(tmp_path)
    assert not graph._wm_step_graph.replaying and not graph._pi_step_graph.replaying

    for step in range(7):  # 3 eager warmups, the capture call, then pure replays
        expected, actual = _on_the_same_draws(SuperMimicLearner.wm_update, eager, graph)
        assert graph._wm_graph.replaying == (step >= 3)
        assert graph._wm_step_graph.replaying == (step >= 3)
        for reference, value in zip(expected, actual, strict=True):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
        _assert_same_step_state(eager, graph)

        expected, actual = _on_the_same_draws(SuperMimicLearner.policy_update, eager, graph)
        assert graph._pi_graph.replaying == (step >= 3)
        assert graph._pi_step_graph.replaying == (step >= 3)
        for reference, value in zip(expected, actual, strict=True):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
        _assert_same_step_state(eager, graph)
        # The EMA advanced once per replay, host-side counter included.
        assert graph.pi_avg.n_averaged.item() == step + 1 == graph._ema_updates

    # The cosine schedule of ``train`` reaches the graph through the device rates.
    for learner in (eager, graph):
        learner.opt_wm.set_lr(3e-4)
        learner.opt_pi.set_lr(7.5e-5)
    _assert_reads_the_iteration_rate(graph, 3e-4, 7.5e-5)
    for _ in range(3):
        _on_the_same_draws(SuperMimicLearner.wm_update, eager, graph)
        _on_the_same_draws(SuperMimicLearner.policy_update, eager, graph)
        _assert_same_step_state(eager, graph)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_optimizer_step_graph_zeroes_a_non_finite_gradient_like_eager(tmp_path) -> None:
    eager, graph = _step_pair(tmp_path)
    for _ in range(5):  # past the capture call
        _on_the_same_draws(SuperMimicLearner.policy_update, eager, graph)
    assert graph._pi_step_graph.replaying
    _assert_same_step_state(eager, graph)
    for learner in (eager, graph):
        # Directly onto the gradients, past the gradient graph that would overwrite them.
        for parameter in learner.actor_module.parameters():
            parameter.grad.fill_(float("nan"))
    expected = eager._pi_step()
    actual = graph._pi_step_replayed()
    assert torch.isnan(expected) and torch.isnan(actual)
    # ``no_sync`` training steps with the gradients zeroed instead of skipping.
    _assert_same_step_state(eager, graph)
    assert all(
        torch.count_nonzero(parameter.grad) == 0 for parameter in graph.actor_module.parameters()
    )
    assert any(torch.count_nonzero(buffer) for buffer in graph.opt_pi.momentum)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_optimizer_step_graph_resumes_from_an_eager_checkpoint_bitwise(tmp_path) -> None:
    teacher, _ = _step_pair(tmp_path / "teacher")
    for _ in range(6):
        teacher.wm_update()
        teacher.policy_update()
    teacher.save()
    checkpoint = tmp_path / "teacher" / "eager" / "last.pt"

    # Fresh learners: eager, and with the step graphs warming up again after ``load``.
    eager, graph = _step_pair(tmp_path / "resumed")
    for learner in (eager, graph):
        learner.load(checkpoint)
    assert not graph._wm_step_graph.replaying and not graph._pi_step_graph.replaying
    for step in range(7):
        expected, actual = _on_the_same_draws(SuperMimicLearner.wm_update, eager, graph)
        for reference, value in zip(expected, actual, strict=True):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
        expected, actual = _on_the_same_draws(SuperMimicLearner.policy_update, eager, graph)
        assert graph._wm_step_graph.replaying == (step >= 3)
        assert graph._pi_step_graph.replaying == (step >= 3)
        for reference, value in zip(expected, actual, strict=True):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
        _assert_same_step_state(eager, graph)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_optimizer_step_graph_replay_never_synchronizes(tmp_path) -> None:
    _, graph = _step_pair(tmp_path)
    for _ in range(4):
        graph.wm_update()
        graph.policy_update()
    assert graph._wm_step_graph.replaying and graph._pi_step_graph.replaying
    torch.cuda.synchronize()
    with warnings.catch_warnings():
        # The mode is a prototype; its warning is not what this test is about.
        warnings.simplefilter("ignore", UserWarning)
        torch.cuda.set_sync_debug_mode(2)  # any synchronizing CUDA operation raises
        try:
            graph._wm_step_graph.step(graph._wm_step_body, {})
            graph._pi_step_graph.step(graph._pi_step_body, {})
        finally:
            torch.cuda.set_sync_debug_mode(0)


class _FullStatsFakeEnv(FakeEnv):
    """FakeEnv whose transitions always carry the episode statistics.

    Masked to zero on rows without an end, as the real env publishes them; FakeEnv adds
    the keys only on steps where some episode ended.
    """

    def step(self, actions: torch.Tensor) -> FakeState:
        steps = self.state.info[STATE_KEY]["ep_step"] + 1
        state = super().step(actions)
        transition = state.info[TRANSITION_KEY]
        done = transition["done"]
        length = torch.where(done, steps, torch.zeros_like(steps)).float()
        transition["ep_len"] = length
        transition["ep_ret_norm"] = torch.where(
            done,
            transition["r"] / (length * self.mdp.max_step_reward),
            torch.zeros_like(length),
        )
        return state


class _FullStatsExamEnv(ExamFakeEnv, _FullStatsFakeEnv):
    """The exam env, on transitions that always carry the episode statistics."""


def _collect_pair(tmp_path, env_type, **overrides):
    """Learners that differ only in ``collect_graph``, on an env that lives on their device.

    The MDP draws the real MDP's uniform observation noise, so the comparison covers the
    generator as well: a replay has to consume what the eager step consumes.
    """
    cfg = _eager(stats_on_device=True, pi_ema=0.995, **overrides)
    learners = []
    for name, collect_graph in (("eager", False), ("graph", True)):
        env = env_type(device="cuda")
        env.mdp = _GraphCheckMdp()
        env.mdp.noise = 0.05
        env.mdp.to("cuda")
        learner = make_learner(
            env, replace(cfg, collect_graph=collect_graph), tmp_path / name, device="cuda"
        )
        learners.append(learner)
    return learners


def _assert_same_collect_state(expected: SuperMimicLearner, actual: SuperMimicLearner) -> None:
    """Everything a collect step moves, bit for bit: history, normalizers, buffer,
    statistics, and the env itself (so the actions taken were the same)."""
    for name in ("obs_hist", "_dev_stats"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)
    for name in ("actor_module", "pi_avg", "wm"):
        for reference, value in zip(
            getattr(expected, name).state_dict().values(),
            getattr(actual, name).state_dict().values(),
            strict=True,
        ):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
    assert actual.buffer.ptr == expected.buffer.ptr
    assert actual.buffer.size == expected.buffer.size
    assert actual.sim_steps == expected.sim_steps
    for key, reference in expected.buffer.data.items():
        torch.testing.assert_close(actual.buffer.data[key], reference, rtol=0, atol=0)
    expected_info = expected.env.state.info[STATE_KEY]
    actual_info = actual.env.state.info[STATE_KEY]
    for (name, reference), (other, value) in zip(
        expected_info.items(), actual_info.items(), strict=True
    ):
        assert name == other
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("env_type", [_FullStatsFakeEnv, FakeEnv])
def test_collect_graph_matches_the_eager_step_bitwise(tmp_path, env_type) -> None:
    eager, graph = _collect_pair(tmp_path, env_type)
    for step in range(14):
        # One step each from the same generator state.
        for learner in (eager, graph):
            state = torch.cuda.get_rng_state()
            learner.collect(1)
            if learner is eager:
                torch.cuda.set_rng_state(state)
        if env_type is _FullStatsFakeEnv:
            # Every step has what the post-step graph reads: 3 eager warmups, the capture
            # call, then pure replays.
            assert graph._collect_post_graph.replaying == (step >= 3)
        else:
            # FakeEnv reports episode statistics on every third step only. The graph is
            # first recorded with the fields of a step without them (``term``) and
            # re-recorded once the first step with them (step 2) shows the fuller set; a
            # step without them takes the eager path, and the fourth step with them
            # after that is the capture.
            assert graph._collect_post_graph.replaying == (step >= 11)
        assert graph._collect_act_graph.replaying == (step >= 3)
        _assert_same_collect_state(eager, graph)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_collect_graph_records_the_exam_branch_when_exams_activate(tmp_path) -> None:
    cfg = _eager(
        stats_on_device=True,
        pi_ema=0.995,
        exam_start_iter=1,
        exam_frac=0.5,
        exam_share_ramp=0.9,
        exam_ramp_iters=4,
    )
    # Six iterations, one collect step each: the re-warm-up after the activation completes.
    run = make_run(iterations=6, log_every=1, checkpoint_every=1000)
    eager, graph = (
        make_learner(
            _FullStatsExamEnv(device="cuda"),
            replace(cfg, collect_graph=on),
            tmp_path / name,
            device="cuda",
        )
        for name, on in (("eager", False), ("graph", True))
    )
    # Each ``train`` from the generator state the constructor seeds (they run one after
    # the other, and the first one consumes the stream).
    assert eager.train(run=run)["completed"]
    torch.manual_seed(SEED)
    assert graph.train(run=run)["completed"]
    # The graphs were recorded before the exams and again, with the exam branch, after.
    assert graph._exam_rows == eager._exam_rows == 4
    assert graph._collect_act_graph.replaying and graph._collect_post_graph.replaying
    for name in ("actor_module", "pi_avg", "wm", "critic"):
        for reference, value in zip(
            getattr(eager, name).state_dict().values(),
            getattr(graph, name).state_dict().values(),
            strict=True,
        ):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
    for key, reference in eager.buffer.data.items():
        torch.testing.assert_close(graph.buffer.data[key], reference, rtol=0, atol=0)
    assert eager._exam_share == graph._exam_share
    assert graph._exam_fail_ema == eager._exam_fail_ema


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_collect_graph_replay_never_synchronizes(tmp_path) -> None:
    _, graph = _collect_pair(tmp_path, _FullStatsFakeEnv)
    graph.collect(6)
    assert graph._collect_act_graph.replaying and graph._collect_post_graph.replaying
    info = graph._state_info()
    # The env's last transition still is the one its state carries.
    keys = {key: graph.env.state.info[TRANSITION_KEY][key] for key in graph._post_step_keys}
    torch.cuda.synchronize()
    with warnings.catch_warnings():
        # The mode is a prototype; its warning is not what this test is about.
        warnings.simplefilter("ignore", UserWarning)
        torch.cuda.set_sync_debug_mode(2)  # any synchronizing CUDA operation raises
        try:
            graph._collect_act_graph.step(graph._act_body, info)
            graph._collect_post_graph.step(graph._post_step_body, keys)
        finally:
            torch.cuda.set_sync_debug_mode(0)


# --- ROCm runtime workarounds ------------------------------------------------------------------
# ``is_rocm`` is faked here so that the ROCm paths run on whatever CUDA device the tests
# have: the workarounds are harmless on NVIDIA CUDA, which exercises them as well.


class _RecordingEvent:
    """A ``torch.cuda.Event`` that counts its calls."""

    def __init__(self) -> None:
        self.synchronized = 0
        self.recorded = 0

    def synchronize(self) -> None:
        self.synchronized += 1

    def record(self) -> None:
        self.recorded += 1


class _RecordingGraph:
    """A captured graph that counts its launches."""

    def __init__(self) -> None:
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1


def test_capture_stream_is_the_warmup_stream_on_rocm_only(monkeypatch) -> None:
    warmup = object()
    monkeypatch.setattr(graphs, "is_rocm", lambda: True)
    assert graphs.capture_stream(warmup) is warmup  # type: ignore[arg-type]
    monkeypatch.setattr(graphs, "is_rocm", lambda: False)
    assert graphs.capture_stream(warmup) is None


def test_replay_guard_waits_for_the_previous_launch_on_rocm(monkeypatch) -> None:
    monkeypatch.setattr(graphs, "is_rocm", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", _RecordingEvent)
    graph = _RecordingGraph()
    guard = graphs.ReplayGuard()
    guard.replay(graph)  # the first launch has nothing to wait for
    event = guard._event
    assert graph.replays == 1 and event.synchronized == 0 and event.recorded == 1
    guard.replay(graph)  # the second waits for the first, then re-records the same event
    assert graph.replays == 2 and event.synchronized == 1 and event.recorded == 2
    assert guard._event is event
    guard.reset()  # a dropped graph: its pending launch is not waited for any more
    guard.replay(graph)
    assert graph.replays == 3 and guard._event is not event


def test_replay_guard_is_a_plain_replay_elsewhere(monkeypatch) -> None:
    monkeypatch.setattr(graphs, "is_rocm", lambda: False)
    graph = _RecordingGraph()
    guard = graphs.ReplayGuard()
    guard.replay(graph)
    guard.replay(graph)
    assert graph.replays == 2
    assert guard._event is None


def test_over_rocm_node_budget_decides_from_the_kept_graph(monkeypatch) -> None:
    graph = SimpleNamespace(raw_cuda_graph=lambda: 123)
    monkeypatch.setattr(graphs, "is_rocm", lambda: False)
    assert graphs.over_rocm_node_budget(graph) is False  # not asked anywhere else
    monkeypatch.setattr(graphs, "is_rocm", lambda: True)
    counts = iter((None, graphs.ROCM_GRAPH_NODE_BUDGET, graphs.ROCM_GRAPH_NODE_BUDGET + 1))
    monkeypatch.setattr(graphs, "rocm_graph_node_count", lambda _graph: next(counts))
    assert graphs.over_rocm_node_budget(graph) is False  # the runtime does not tell
    assert graphs.over_rocm_node_budget(graph) is False  # exactly at the budget
    with pytest.warns(UserWarning, match="exceeds the ROCm budget"):
        assert graphs.over_rocm_node_budget(graph) is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_captured_update_stays_eager_over_the_rocm_node_budget(monkeypatch) -> None:
    # With the size check faked over the budget, the capture is dropped and every call runs
    # the body: the results and the generator are those of the plain eager sequence.
    def body(inputs: dict) -> torch.Tensor:
        return inputs["x"] + torch.rand_like(inputs["x"])

    monkeypatch.setattr(graphs, "is_rocm", lambda: True)
    monkeypatch.setattr(graphs, "rocm_graph_node_count", lambda _graph: 10**6)
    captured = CapturedUpdate(warmup=1)
    inputs = {"x": torch.zeros(4096, device="cuda")}

    state = torch.cuda.get_rng_state()
    with pytest.warns(UserWarning, match="exceeds the ROCm budget"):
        # warm-up, refused capture, eager
        outputs = [captured.step(body, inputs).clone() for _ in range(3)]
    after = torch.cuda.get_rng_state()
    assert captured.replaying is False
    assert captured._refused is True

    torch.cuda.set_rng_state(state)
    reference = [body(inputs).clone() for _ in range(3)]
    for value, expected in zip(outputs, reference, strict=True):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
    assert torch.equal(after, torch.cuda.get_rng_state())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_captured_update_retries_the_capture_after_a_reset(monkeypatch) -> None:
    def body(inputs: dict) -> torch.Tensor:
        return inputs["x"] * 2

    monkeypatch.setattr(graphs, "is_rocm", lambda: True)
    monkeypatch.setattr(graphs, "rocm_graph_node_count", lambda _graph: 10**6)
    captured = CapturedUpdate(warmup=1)
    inputs = {"x": torch.ones(8, device="cuda")}
    captured.step(body, inputs)
    with pytest.warns(UserWarning, match="exceeds the ROCm budget"):
        captured.step(body, inputs)
    captured.step(body, inputs)  # eager for good: no second warning
    captured.reset()
    captured.step(body, inputs)
    with pytest.warns(UserWarning, match="exceeds the ROCm budget"):
        captured.step(body, inputs)
