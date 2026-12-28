"""Tests for the public SuperVisualMimic actor components."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import nn

from tests.fakes import FakeEnv, FakeMdp, make_config, make_run
from unisupermimic import (
    DepthEncoder,
    HistoryGoalEncoder,
    MultiEncoderAE,
    SuperMimicLearner,
    VisualTaskSpec,
)
from unisupermimic.models.visual import build_mlp
from unisupermimic.training.sink import SilentSink


def _depth_builder(obs_dim: int, history: int, hidden: tuple[int, ...], latent: int) -> nn.Module:
    return DepthEncoder((4, 3), 1, obs_dim, history, hidden, latent, feature_dim=8)


def _actor(*, no_sync: bool = False) -> MultiEncoderAE:
    """Build a tiny motion/depth actor used by the numerical tests."""
    return MultiEncoderAE(
        obs_dim=6,
        action_dim=2,
        task_specs=[
            VisualTaskSpec(
                "motion",
                3,
                lambda _obs, _history, hidden, latent: build_mlp(3, hidden, latent),
                normalize_goal=True,
            ),
            VisualTaskSpec("vision", 13, _depth_builder),
        ],
        slot_mix={"motion": 0.5, "vision": 0.5},
        latent_dim=4,
        hidden_dims=(8,),
        latent_bc_weight=0.1,
        history_length=2,
        no_sync=no_sync,
    )


class _VisualFakeMdp(FakeMdp):
    """Fake task whose concatenated goal contains a motion target and tiny depth image."""

    goal_dim = 16


class _VisualFakeEnv(FakeEnv):
    """Fake environment with the visual task's goal dimension."""

    def __init__(self, num_envs: int = 2, device: str | torch.device = "cpu") -> None:
        super().__init__(num_envs, device)
        self.mdp = _VisualFakeMdp()


def test_public_exports_and_depth_encoder_shape() -> None:
    encoder = _depth_builder(5, 2, (16,), 4)
    goal = torch.randn(3, 4 * 3 + 1)
    history = torch.randn(3, 2, 5)

    assert isinstance(encoder, HistoryGoalEncoder)
    assert encoder(goal, history).shape == (3, 4)
    assert DepthEncoder.__module__ == "unisupermimic.models.visual"


def test_multiencoder_routes_slots_updates_normalizers_and_exposes_muon_modules() -> None:
    actor = _actor()
    history = torch.randn(4, 2, 6)
    goal = torch.randn(4, 16)

    assert actor.slot_ranges(4) == [(0, 2), (2, 4)]
    assert actor(history, goal).shape == (4, 2)
    assert actor.muon_modules == (*actor.encoders.values(), actor.decoder)

    actor.update_normalizers(history, goal)

    assert actor.obs_normalizer.count.item() == 4
    torch.testing.assert_close(actor.goal_normalizers["motion"].count, torch.tensor(2.0))

    actor.set_slot_mix({"motion": 0.0, "vision": 1.0})
    assert actor.slot_ranges(4) == [(0, 0), (0, 4)]
    assert actor(history, goal).shape == (4, 2)

    with pytest.raises(ValueError, match="sum to 1"):
        actor.set_slot_mix({"motion": 0.2, "vision": 0.2})


def test_latent_bc_gradient_boundary_and_policy_gradients() -> None:
    actor = _actor()
    actor.train()
    history = torch.randn(4, 2, 6, requires_grad=True)
    goal = torch.randn(4, 16, requires_grad=True)

    output = actor(history, goal)
    bc_loss = actor.auxiliary_loss()
    assert bc_loss.shape == (4,)
    torch.testing.assert_close(bc_loss[:2], torch.zeros(2))
    assert torch.all(bc_loss[2:] > 0)
    assert "bc_loss" in actor.auxiliary_stats()

    actor.zero_grad(set_to_none=True)
    bc_loss.sum().backward()
    assert all(parameter.grad is None for parameter in actor.decoder.parameters())
    assert all(parameter.grad is None for parameter in actor.encoders["motion"].parameters())
    assert any(parameter.grad is not None for parameter in actor.encoders["vision"].parameters())
    assert history.grad is None
    assert goal.grad is None

    actor.zero_grad(set_to_none=True)
    output.square().mean().backward()
    assert any(parameter.grad is not None for parameter in actor.decoder.parameters())
    assert any(parameter.grad is not None for parameter in actor.encoders["motion"].parameters())
    assert any(parameter.grad is not None for parameter in actor.encoders["vision"].parameters())
    assert goal.grad is not None


def test_visual_actor_trains_and_roundtrips_through_core_learner(tmp_path) -> None:
    env = _VisualFakeEnv()
    model_spec: dict[str, Any] = {
        "policy": {"name": "visual_fake", "version": 1, "config": {"image_shape": [4, 3]}}
    }
    learner = SuperMimicLearner(
        env,
        make_config(),
        tmp_path,
        actor_factory=lambda _mdp, config: _actor(no_sync=config.no_sync),
        model_spec=model_spec,
        seed=7,
    )
    try:
        learner.train(run=make_run(), sink=SilentSink())
        checkpoint = torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=True)

        assert checkpoint["model_spec"] == model_spec
        assert checkpoint["models"]["policy"]

        restored = _actor(no_sync=learner.config.no_sync)
        restored.load_state_dict(checkpoint["models"]["policy"])
        for name, tensor in learner.actor_module.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[name], tensor.cpu())
    finally:
        learner.close()
