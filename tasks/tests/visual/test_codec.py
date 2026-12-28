import pytest
import torch

from unisupermimic.training.kernels import world_model_error
from unisupermimic_g1.visual.codec import GenCoordCodec


def _state(batch=2, joints=3):
    position = torch.zeros(batch, 3)
    rotation = torch.eye(3).expand(batch, -1, -1).clone()
    linear = torch.zeros(batch, 3)
    angular = torch.zeros(batch, 3)
    q = torch.zeros(batch, joints)
    qd = torch.zeros(batch, joints)
    return position, rotation, linear, angular, q, qd


def test_gencoord_feature_target_and_error_dimensions():
    codec = GenCoordCodec(3, torch.zeros(3))
    state = _state()
    assert codec.features(state).shape == (2, 16)
    assert codec.targets(state, state).shape == (2, 9)
    assert codec.error(state, state).shape == (2, 18)
    assert codec.flatten(state).shape == (2, 19)
    torch.testing.assert_close(
        codec.error_floor,
        torch.tensor([0.01] * 3 + [0.02] * 9 + [0.1] * 3 + [3.14] * 3),
    )


def test_gencoord_integration_is_differentiable():
    codec = GenCoordCodec(2, torch.zeros(2))
    state = _state(1, 2)
    target = torch.zeros(1, 8, requires_grad=True)
    next_state = codec.integrate(state, target, torch.zeros(1, 2))
    next_state[0].sum().backward()
    assert target.grad is not None
    assert torch.isfinite(target.grad).all()


@pytest.mark.parametrize("perturbation", ["root_pos", "root_yaw", "joint_pos"])
def test_integrated_state_perturbations_have_wm_loss_and_gradient(perturbation):
    codec = GenCoordCodec(3, torch.zeros(3))
    target = _state(1, 3)
    parameter = torch.tensor(0.2, requires_grad=True)
    position, rotation, linear, angular, joint_pos, joint_vel = target
    if perturbation == "root_pos":
        predicted_position = torch.stack(
            (parameter, parameter.new_zeros(()), parameter.new_zeros(()))
        ).unsqueeze(0)
        predicted = (predicted_position, rotation, linear, angular, joint_pos, joint_vel)
    elif perturbation == "root_yaw":
        zero = parameter.new_zeros(())
        one = parameter.new_ones(())
        predicted_rotation = torch.stack(
            (
                torch.stack((parameter.cos(), -parameter.sin(), zero)),
                torch.stack((parameter.sin(), parameter.cos(), zero)),
                torch.stack((zero, zero, one)),
            )
        ).unsqueeze(0)
        predicted = (position, predicted_rotation, linear, angular, joint_pos, joint_vel)
    else:
        predicted_joint_pos = torch.stack(
            (parameter, parameter.new_zeros(()), parameter.new_zeros(()))
        ).unsqueeze(0)
        predicted = (position, rotation, linear, angular, predicted_joint_pos, joint_vel)

    predicted_window = tuple(value.unsqueeze(1) for value in predicted)
    next_states = codec.flatten(target).unsqueeze(1)
    loss, _ = world_model_error(
        codec,
        predicted_window,
        next_states,
        torch.ones(1, 1),
        torch.ones(codec.error_dim),
        codec.error_floor,
    )
    loss.backward()
    assert loss.detach() > 0
    assert parameter.grad is not None and parameter.grad.abs() > 0
