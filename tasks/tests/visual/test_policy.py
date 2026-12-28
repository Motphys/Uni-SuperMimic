from types import SimpleNamespace
from typing import cast

import pytest
import torch
import torch.nn as nn

from unisupermimic import ALGORITHM, CHECKPOINT_FORMAT
from unisupermimic.models.visual import MultiEncoderAE as CoreMultiEncoderAE
from unisupermimic_g1.visual.models.factory import build_visual_actor
from unisupermimic_g1.visual.models.visual_policy import (
    DepthEncoder,
    MultiEncoderAE,
    VisualTaskSpec,
)
from unisupermimic_g1.visual.scripts.evaluate import load_deployed_policy, load_light_checkpoint


def _depth_builder(obs_dim, history, hidden, latent):
    return DepthEncoder((8, 12), 3, obs_dim, history, hidden, latent, feature_dim=16)


def test_light_snapshot_loads_deployed_policy_without_optimizer_state():
    source = nn.Linear(3, 2)
    target = nn.Linear(3, 2)
    learner = SimpleNamespace(pi_avg=None, actor_module=target)

    load_deployed_policy(learner, {"models": {"policy": source.state_dict()}})

    for actual, expected in zip(target.parameters(), source.parameters(), strict=True):
        torch.testing.assert_close(actual, expected)


def test_numbered_light_checkpoint_is_accepted_and_full_checkpoint_is_rejected(tmp_path):
    payload = {
        "format": CHECKPOINT_FORMAT,
        "algorithm": ALGORITHM,
        "config": {},
        "models": {"policy": {}},
    }
    light = tmp_path / "ckpt_000123.pt"
    torch.save(payload, light)
    assert load_light_checkpoint(light)["format"] == CHECKPOINT_FORMAT

    full = tmp_path / "ckpt_000124.pt"
    torch.save({**payload, "optimizers": {}}, full)
    with pytest.raises(ValueError, match="without optimizers"):
        load_light_checkpoint(full)


def test_depth_encoder_shape():
    encoder = _depth_builder(5, 2, (16,), 4)
    goal = torch.randn(3, 8 * 12 + 3)
    history = torch.randn(3, 2, 5)
    assert encoder(goal, history).shape == (3, 4)


def test_legacy_module_reexports_core_visual_actor_types():
    assert MultiEncoderAE is CoreMultiEncoderAE


def test_factory_builds_motion_anchor_and_vision_slots():
    actor = build_visual_actor(
        obs_dim=5,
        action_dim=2,
        history_length=2,
        image_shape=(8, 12),
        command_dim=3,
        motion_goal_dim=6,
        latent_dim=4,
        hidden_dims=(16,),
        feature_dim=16,
    )

    assert actor._task_names == ["motion", "vision"]
    assert actor.slot_ranges(4) == [(0, 2), (2, 4)]
    assert actor(torch.randn(4, 2, 5), torch.randn(4, 6 + 99)).shape == (4, 2)


def test_factory_reuses_embedding_when_goal_is_packed_with_differentiable_motion():
    actor = build_visual_actor(
        obs_dim=5,
        action_dim=2,
        history_length=2,
        image_shape=(4, 3),
        command_dim=1,
        motion_goal_dim=3,
        latent_dim=4,
        hidden_dims=(8,),
        feature_dim=8,
    )
    vision = cast(DepthEncoder, actor.encoders["vision"])
    embed_calls = 0

    def count_cnn_forward(_module: nn.Module, _inputs: tuple[object, ...], _output: object) -> None:
        nonlocal embed_calls
        embed_calls += 1

    handle = vision.cnn.register_forward_hook(count_cnn_forward)
    motion_goal = torch.randn(4, 3, requires_grad=True)
    depth_goal = torch.randn(4, 13)
    goal = torch.cat((motion_goal, depth_goal), dim=-1)
    vision_goal = torch.split(goal, [3, 13], dim=-1)[1]
    assert vision_goal.requires_grad

    actor(torch.randn(4, 2, 5), goal)
    handle.remove()
    assert embed_calls == 1

    actor.auxiliary_loss().sum().backward()
    if motion_goal.grad is not None:
        assert torch.count_nonzero(motion_goal.grad) == 0


def test_latent_bc_gradient_boundary_and_main_policy_gradients():
    specs = [
        VisualTaskSpec("motion", 6, lambda o, h, x, z: torch.nn.Linear(6, z)),
        VisualTaskSpec("vision", 99, _depth_builder),
    ]
    actor = MultiEncoderAE(
        5,
        2,
        specs,
        {"motion": 0.5, "vision": 0.5},
        hidden_dims=(16,),
        latent_bc_weight=0.1,
        history_length=2,
    )
    actor.train()
    history = torch.randn(4, 2, 5, requires_grad=True)
    goals = torch.randn(4, 6 + 99, requires_grad=True)

    output = actor(history, goals)
    bc = actor.auxiliary_loss()
    assert actor.slot_ranges(4) == [(0, 2), (2, 4)]
    torch.testing.assert_close(bc[:2], torch.zeros(2))
    assert torch.all(bc[2:] > 0)

    actor.zero_grad(set_to_none=True)
    bc.sum().backward()
    assert all(parameter.grad is None for parameter in actor.decoder.parameters())
    assert all(parameter.grad is None for parameter in actor.encoders["motion"].parameters())
    assert any(parameter.grad is not None for parameter in actor.encoders["vision"].parameters())
    assert history.grad is None
    assert goals.grad is None

    actor.zero_grad(set_to_none=True)
    output.square().mean().backward()
    assert any(parameter.grad is not None for parameter in actor.decoder.parameters())
    assert any(parameter.grad is not None for parameter in actor.encoders["motion"].parameters())
    assert any(parameter.grad is not None for parameter in actor.encoders["vision"].parameters())
