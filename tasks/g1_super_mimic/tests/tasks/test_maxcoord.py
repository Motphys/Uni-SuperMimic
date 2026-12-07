"""Maximal-coordinate codec and analytic-IK round trips on the real G1 MJCF."""

from pathlib import Path

import pytest
import torch

from unisupermimic.contracts.geometry import so3_exp
from unisupermimic_g1.tasks.g1_super_mimic.kinematics import G1Kinematics
from unisupermimic_g1.tasks.g1_super_mimic.maxcoord import MaxCoordCodec
from unisupermimic_g1.tasks.g1_super_mimic.robot import NUM_JOINTS, default_joint_pos_list

ROOT = Path(__file__).resolve().parents[4]
MJCF = ROOT / "tasks/g1_super_mimic/src/unisupermimic_g1/assets/robots/g1/supermimic.xml"


@pytest.fixture(scope="module")
def codec() -> MaxCoordCodec:
    if not (MJCF.parent / "assets").is_dir():
        pytest.skip("G1 mesh assets are not installed")
    kin = G1Kinematics(str(MJCF), "cpu")
    return MaxCoordCodec(kin, str(MJCF), NUM_JOINTS)


def test_zero_increment_identity_and_dimensions(codec: MaxCoordCodec) -> None:
    q = torch.tensor(default_joint_pos_list()).unsqueeze(0)
    state = (
        torch.tensor([[0.0, 0.0, 0.8]]),
        torch.eye(3).unsqueeze(0),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        q,
        torch.zeros_like(q),
    )
    assert (codec.state_dim, codec.feature_dim, codec.increment_dim, codec.error_dim) == (
        71,
        214,
        84,
        201,
    )
    target = codec.targets(state, state)
    assert codec.increments(state, state).shape == (1, 201)
    reconstructed = codec.integrate(state, target, torch.zeros_like(q))
    torch.testing.assert_close(target, torch.zeros_like(target))
    torch.testing.assert_close(reconstructed[0], state[0])
    torch.testing.assert_close(reconstructed[4], q, rtol=0, atol=1e-6)
    torch.testing.assert_close(
        codec.error(reconstructed, state), torch.zeros(1, 201), atol=1e-5, rtol=0
    )


def test_projected_gravity_has_the_downward_sign(codec: MaxCoordCodec) -> None:
    q = torch.tensor(default_joint_pos_list()).unsqueeze(0)
    rotation = so3_exp(torch.tensor([[0.2, -0.3, 0.4]]))
    state = (
        torch.tensor([[0.0, 0.0, 0.8]]),
        rotation,
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        q,
        torch.zeros_like(q),
    )
    torch.testing.assert_close(codec.features(state)[0, -3:], -rotation[0, :, 2])


def test_integration_is_differentiable(codec: MaxCoordCodec) -> None:
    q = torch.tensor(default_joint_pos_list()).unsqueeze(0).requires_grad_(True)
    state = (
        torch.tensor([[0.0, 0.0, 0.8]]),
        torch.eye(3).unsqueeze(0),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        q,
        torch.zeros_like(q),
    )
    target = torch.zeros(1, codec.increment_dim)
    reconstructed = codec.integrate(state, target, torch.zeros_like(q))
    reconstructed[4].square().mean().backward()
    assert q.grad is not None
    assert torch.isfinite(q.grad).all()
