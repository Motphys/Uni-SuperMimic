"""The floating-base state codec: layout, invariances and structured integration."""

from __future__ import annotations

import pytest
import torch

from unisupermimic.contracts.codec import (
    FloatingBaseCodec,
    FloatingBaseState,
    flatten_state,
    invariant_features,
    unflatten_state,
)
from unisupermimic.contracts.geometry import matvec, so3_exp


def state(batch_size: int, num_joints: int) -> FloatingBaseState:
    rotation = so3_exp(torch.randn(batch_size, 3) * 0.5)
    return (
        torch.randn(batch_size, 3),
        rotation,
        torch.randn(batch_size, 3),
        torch.randn(batch_size, 3),
        torch.randn(batch_size, num_joints),
        torch.randn(batch_size, num_joints),
    )


def test_dimensions_follow_the_joint_count() -> None:
    codec = FloatingBaseCodec(3)
    assert codec.state_dim == codec.feature_dim == 19
    assert codec.increment_dim == 18
    assert codec.action_dim == 3
    assert codec.error_floor.shape == (18,)
    torch.testing.assert_close(codec.error_floor[:6], torch.tensor([3e-3] * 3 + [5e-3] * 3))
    torch.testing.assert_close(codec.error_floor[12:], torch.tensor([3e-3] * 3 + [5e-2] * 3))
    assert codec.spec() == {
        "type": "floating_base",
        "num_joints": 3,
        "structured": False,
        "accel": False,
        "dt": 0.02,
    }
    # Zero joints is a free body: the object part of a task's composite codec.
    free_body = FloatingBaseCodec(0)
    assert free_body.state_dim == free_body.feature_dim == 13
    assert free_body.action_dim == 0 and free_body.increment_dim == 12
    for bad in (-1, True, 2.0):
        with pytest.raises(ValueError, match="num_joints must be a non-negative int"):
            FloatingBaseCodec(bad)
    with pytest.raises(ValueError, match="dt must be positive"):
        FloatingBaseCodec(3, dt=0.0)


def test_accel_codec_predicts_only_velocity_increments() -> None:
    codec = FloatingBaseCodec(3, accel=True)
    batch = state(2, 3)
    assert codec.increment_dim == 9
    assert codec.error_dim == 18
    assert codec.targets(batch, batch).shape == (2, 9)
    assert codec.increments(batch, batch).shape == (2, 18)
    stationary = (
        batch[0],
        batch[1],
        torch.zeros_like(batch[2]),
        torch.zeros_like(batch[3]),
        batch[4],
        torch.zeros_like(batch[5]),
    )
    reconstructed = codec.integrate(stationary, torch.zeros(2, 9), torch.zeros(2, 3))
    for actual, expected in zip(reconstructed, stationary, strict=True):
        torch.testing.assert_close(actual, expected)
    assert codec.spec()["accel"] is True
    with pytest.raises(ValueError, match="mutually exclusive"):
        FloatingBaseCodec(3, structured=True, accel=True)


def test_flatten_unflatten_round_trip() -> None:
    codec = FloatingBaseCodec(4, structured=True)
    current = state(6, 4)

    flat = codec.flatten(current)
    restored = codec.unflatten(flat)

    assert flat.shape == (6, 21)
    assert flat.dtype == torch.float32
    assert restored[1].shape == (6, 3, 3)
    torch.testing.assert_close(restored[0], current[0], rtol=0, atol=0)
    for actual, expected in zip(restored[2:], current[2:], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # The free functions are what the codec methods call.
    torch.testing.assert_close(flat, flatten_state(current), rtol=0, atol=0)
    for actual, expected in zip(unflatten_state(flat), restored, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Rotation matrices come back as proper rotations.
    torch.testing.assert_close(
        restored[1] @ restored[1].transpose(-1, -2), torch.eye(3).expand(6, 3, 3), atol=1e-5, rtol=0
    )


def test_features_ignore_heading_and_horizontal_position() -> None:
    codec = FloatingBaseCodec(3)
    torch.manual_seed(1)
    current = state(5, 3)
    # The same body seen from another yaw and another horizontal offset.
    yaw = so3_exp(torch.tensor([[0.0, 0.0, 0.7]])).expand(5, 3, 3)
    moved: FloatingBaseState = (
        matvec(yaw, current[0]) + torch.tensor([1.0, -2.0, 0.0]),
        yaw @ current[1],
        matvec(yaw, current[2]),
        matvec(yaw, current[3]),
        current[4],
        current[5],
    )

    features = codec.features(current)

    assert features.shape == (5, 19)
    torch.testing.assert_close(features, codec.features(moved), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(features, invariant_features(current), rtol=0, atol=0)


def test_features_are_differentiable_through_rotation() -> None:
    codec = FloatingBaseCodec(2)
    perturbation = torch.zeros(4, 3, requires_grad=True)
    current = state(4, 2)
    rotated: FloatingBaseState = (current[0], so3_exp(perturbation) @ current[1], *current[2:])

    (gradient,) = torch.autograd.grad(codec.features(rotated).square().sum(), perturbation)

    assert gradient.shape == (4, 3)
    assert torch.isfinite(gradient).all()


def test_zero_increment_is_the_identity_unstructured() -> None:
    codec = FloatingBaseCodec(3)
    torch.manual_seed(3)
    current = state(7, 3)

    same = codec.integrate(current, torch.zeros(7, 18), torch.zeros(7, 3))

    for actual, expected in zip(same, current, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    error = codec.error(same, current)
    torch.testing.assert_close(error, torch.zeros_like(error), rtol=0, atol=1e-6)


def test_structured_targets_round_trip_through_integration() -> None:
    torch.manual_seed(7)
    codec = FloatingBaseCodec(3, structured=True, dt=0.1)
    current = state(5, 3)
    correction = torch.randn(5, codec.increment_dim)

    next_state = codec.integrate(current, correction, torch.zeros(5, 3))

    torch.testing.assert_close(codec.targets(current, next_state), correction)


def test_structured_zero_output_follows_velocity_drift() -> None:
    codec = FloatingBaseCodec(2, structured=True, dt=0.02)
    current: FloatingBaseState = (
        torch.tensor([[1.0, 2.0, 3.0]]),
        torch.eye(3).unsqueeze(0),
        torch.tensor([[4.0, 5.0, 6.0]]),
        torch.tensor([[0.1, 0.2, 0.3]]),
        torch.tensor([[1.0, 2.0]]),
        torch.tensor([[7.0, 8.0]]),
    )

    next_state = codec.integrate(current, torch.zeros(1, 16), torch.zeros(1, 2))

    old_weight = 0.02 * (1 - codec.DRIFT_NEW_VELOCITY_WEIGHT)
    new_weight = 0.02 * codec.DRIFT_NEW_VELOCITY_WEIGHT
    torch.testing.assert_close(next_state[0], current[0] + (old_weight + new_weight) * current[2])
    torch.testing.assert_close(next_state[2], current[2])
    torch.testing.assert_close(next_state[3], current[3])
    torch.testing.assert_close(next_state[4], current[4] + (old_weight + new_weight) * current[5])
    torch.testing.assert_close(next_state[5], current[5])
    # Unstructured, the same zero output is the identity instead.
    plain = FloatingBaseCodec(2).integrate(current, torch.zeros(1, 16), torch.zeros(1, 2))
    torch.testing.assert_close(plain[0], current[0], rtol=0, atol=0)


def test_unstructured_targets_are_the_plain_increments() -> None:
    codec = FloatingBaseCodec(3)
    current, following = state(4, 3), state(4, 3)

    torch.testing.assert_close(
        codec.targets(current, following), codec.increments(current, following)
    )
    torch.testing.assert_close(
        codec.error(following, current), codec.increments(current, following)
    )
    # Structured targets differ from the plain increments only in the position groups.
    structured = FloatingBaseCodec(3, structured=True)
    targets = structured.targets(current, following)
    increments = structured.increments(current, following)
    # [position(3), rotation(3), lin_vel(3), ang_vel(3), joint_pos(J), joint_vel(J)]:
    # only the three position groups carry the drift residual.
    torch.testing.assert_close(targets[..., 6:12], increments[..., 6:12], rtol=0, atol=0)
    torch.testing.assert_close(targets[..., 15:], increments[..., 15:], rtol=0, atol=0)
    assert not torch.allclose(targets[..., 0:6], increments[..., 0:6])
    assert not torch.allclose(targets[..., 12:15], increments[..., 12:15])


def test_device_copy_is_a_copy() -> None:
    codec = FloatingBaseCodec(3)
    assert codec.to("cpu") is codec
    if not torch.cuda.is_available():
        return
    moved = codec.to("cuda")
    assert moved is not codec and moved.error_floor.device.type == "cuda"
    assert codec.error_floor.device.type == "cpu"
    torch.testing.assert_close(moved.error_floor.cpu(), codec.error_floor)
