"""SuperVisualMimic GenCoord representation, integration, loss and generic-hook regressions."""

from __future__ import annotations

import math

import pytest
import torch

from tests.fakes import FakeEnv, eager_config, make_learner
from unisupermimic import FloatingBaseCodec, WorldModel
from unisupermimic.contracts.codec import FloatingBaseState, flatten_state
from unisupermimic.contracts.geometry import matvec, so3_exp
from unisupermimic.training.kernels import (
    world_model_error,
    world_model_rollout,
    world_model_steps,
)
from unisupermimic_g1.visual.gencoord import GenCoordCodec


@pytest.fixture(autouse=True)
def _preserve_random_state():
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        yield


def _state(
    shape: tuple[int, ...], num_joints: int, device: str | torch.device = "cpu"
) -> FloatingBaseState:
    return (
        torch.randn(*shape, 3, device=device),
        so3_exp(0.2 * torch.randn(*shape, 3, device=device)),
        torch.randn(*shape, 3, device=device),
        torch.randn(*shape, 3, device=device),
        torch.randn(*shape, num_joints, device=device),
        torch.randn(*shape, num_joints, device=device),
    )


def test_gencoord_dimensions_and_representation() -> None:
    codec = GenCoordCodec()
    state = _state((5,), 29)

    features = codec.features(state)

    assert codec.state_dim == 71
    assert codec.feature_dim == 68
    assert codec.increment_dim == 35
    assert codec.action_dim == 29
    assert features.shape == (5, 68)
    rotation_t = state[1].transpose(-1, -2)
    gravity = torch.tensor([0.0, 0.0, -1.0]).expand(5, 3)
    expected = torch.cat(
        (
            state[0][:, 2:3],
            matvec(rotation_t, gravity),
            matvec(rotation_t, state[2]),
            matvec(rotation_t, state[3]),
            state[4],
            state[5],
        ),
        -1,
    )
    torch.testing.assert_close(features, expected)
    assert codec.spec() == {"type": "gencoord", "num_joints": 29, "dt": 0.02, "decimation": 4}
    with pytest.raises(ValueError, match="decimation must be a positive int"):
        GenCoordCodec(decimation=0)


def test_gencoord_semi_implicit_integration_matches_reference_equations() -> None:
    codec = GenCoordCodec(2, dt=0.1)
    state: FloatingBaseState = (
        torch.tensor([[1.0, 2.0, 3.0]]),
        torch.eye(3).unsqueeze(0),
        torch.tensor([[0.4, -0.2, 0.6]]),
        torch.tensor([[0.1, -0.3, 0.2]]),
        torch.tensor([[1.0, 2.0]]),
        torch.tensor([[0.5, -1.0]]),
    )
    prediction = torch.tensor([[0.2, -0.1, 0.3, 0.05, 0.1, -0.05, 0.25, -0.5]])

    actual = codec.integrate(state, prediction, torch.zeros(1, 2))

    c = codec.substep_coeff
    delta_v, delta_w, delta_qdot = prediction.split((3, 3, 2), -1)
    torch.testing.assert_close(actual[0], state[0] + (state[2] + c * delta_v) * codec.dt)
    torch.testing.assert_close(
        actual[1], so3_exp((state[3] + c * delta_w) * codec.dt), rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(actual[2], state[2] + delta_v)
    torch.testing.assert_close(actual[3], state[3] + delta_w)
    torch.testing.assert_close(actual[4], state[4] + (state[5] + c * delta_qdot) * codec.dt)
    torch.testing.assert_close(actual[5], state[5] + delta_qdot)
    expected_body_v = matvec(actual[1].transpose(-1, -2), actual[2])
    torch.testing.assert_close(codec.features(actual)[:, 4:7], expected_body_v)
    torch.testing.assert_close(
        codec.targets(state, actual),
        torch.cat((delta_v, delta_w, delta_qdot), -1),
        rtol=1e-5,
        atol=1e-6,
    )


def test_gencoord_bryson_group_mse_matches_reference() -> None:
    codec = GenCoordCodec(2)
    predicted = _state((2, 3), 2)
    target = _state((2, 3), 2)
    mask = torch.ones(2, 3)

    loss, last_error = codec.window_error(predicted, target, mask)

    squared_groups = (
        (predicted[0] - target[0]).square(),
        (math.sqrt(0.5) * (predicted[1] - target[1]).flatten(-2)).square(),
        (predicted[4] - target[4]).square(),
        (predicted[5] - target[5]).square(),
    )
    widths = (3, 9, 2, 2)
    nominals = (0.01, 0.02, 0.1, 3.14)
    group_mse = torch.stack([squared.mean() for squared in squared_groups])
    expected = sum(
        width * mse / nominal**2 / 70
        for width, mse, nominal in zip(widths, group_mse, nominals, strict=True)
    )
    expected_rows = sum(
        width * squared.mean(-1) / nominal**2 / 70
        for width, squared, nominal in zip(widths, squared_groups, nominals, strict=True)
    )
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(last_error, expected_rows[:, -1])


def test_gencoord_raw_output_and_eight_state_window_have_seven_transitions() -> None:
    torch.manual_seed(3)
    codec = GenCoordCodec(2)
    model = WorldModel(codec, 0, hidden=(16, 16))
    output = model.net[-1]
    assert isinstance(output, torch.nn.Linear)
    with torch.no_grad():
        output.weight.normal_(0, 0.02)
        output.bias.normal_(0, 0.02)
        model.out_norm.mean.fill_(100.0)
        model.out_norm.var.fill_(100.0)
    states = _state((3, 8), 2)
    targets = _state((3, 8), 2)
    actions = torch.randn(3, 8, 2)
    calls = 0

    def step(state, action, context, aux):
        nonlocal calls
        calls += 1
        return model.step(state, action, context, aux)

    predicted = world_model_rollout(
        codec, step, flatten_state(states), actions, None, {}, 8, lambda value: value
    )
    next_states = flatten_state(targets)
    mask = torch.ones(3, 8)
    loss, last_error = world_model_error(
        codec, predicted, next_states, mask, model.inc_norm.std(), codec.error_floor
    )

    assert calls == 7
    assert world_model_steps(codec, 8) == 7
    assert predicted[0].shape == (3, 7, 3)
    raw = torch.randn(3, codec.increment_dim)
    torch.testing.assert_close(
        codec.denormalize(raw, model.out_norm.mean, model.out_norm.std()), raw
    )
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters()]
    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert output.weight.grad is not None and torch.count_nonzero(output.weight.grad) > 0
    assert last_error.shape == (3,)


def test_default_codec_keeps_original_window_and_online_scaled_loss() -> None:
    codec = FloatingBaseCodec(2)
    predicted = _state((2, 8), 2)
    target = _state((2, 8), 2)
    next_states = flatten_state(target)
    mask = torch.ones(2, 8)
    std = torch.linspace(0.5, 1.5, codec.increment_dim)

    loss, last_error = world_model_error(
        codec, predicted, next_states, mask, std, codec.error_floor
    )

    scaled = (codec.error(predicted, target) / torch.maximum(std, codec.error_floor)).square()
    expected_rows = scaled.mean(-1)
    torch.testing.assert_close(loss, (expected_rows * mask).sum() / 2)
    torch.testing.assert_close(last_error, expected_rows[:, -1])
    assert world_model_steps(codec, 8) == 8
    assert getattr(codec, "running_output_norm", True)


def test_gencoord_learner_disables_only_output_and_increment_normalizers(tmp_path) -> None:
    env = FakeEnv()
    env.mdp.codec = GenCoordCodec(2)
    learner = make_learner(env, eager_config(wm_window=4), tmp_path)

    learner.collect(12)
    loss, last_error = learner.wm_update()

    assert learner.wm.in_norm.count > 0
    assert learner.wm.out_norm.count == 0
    assert learner.wm.inc_norm.count == 0
    assert torch.isfinite(loss)
    assert torch.isfinite(last_error)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gencoord_cuda_rollout_loss_and_backward() -> None:
    torch.manual_seed(7)
    codec = GenCoordCodec().to("cuda")
    model = WorldModel(codec, 0, hidden=(32, 32), amp_dtype=torch.bfloat16).cuda()
    states = flatten_state(_state((4, 8), 29, "cuda"))
    targets = flatten_state(_state((4, 8), 29, "cuda"))
    actions = torch.randn(4, 8, 29, device="cuda")

    predicted = world_model_rollout(
        codec, model.step, states, actions, None, {}, 8, lambda value: value
    )
    loss, last_error = world_model_error(
        codec,
        predicted,
        targets,
        torch.ones(4, 8, device="cuda"),
        model.inc_norm.std(),
        codec.error_floor,
    )
    loss.backward()

    assert predicted[0].shape == (4, 7, 3)
    assert loss.device.type == "cuda" and last_error.device.type == "cuda"
    assert torch.isfinite(loss) and torch.isfinite(last_error).all()
    output = model.net[-1]
    assert isinstance(output, torch.nn.Linear)
    assert output.weight.grad is not None
    assert torch.isfinite(output.weight.grad).all()
    assert torch.count_nonzero(output.weight.grad) > 0
