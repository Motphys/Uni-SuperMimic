"""SuperVisualMimic dual-encoder actor, alignment and architecture-contract tests."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from unisupermimic import MuonAdam, SuperMimicConfig
from unisupermimic_g1.architectures import (
    actor_factory_for_spec,
    model_spec_from_checkpoint,
    model_spec_from_config,
)
from unisupermimic_g1.visual.policy import (
    ACTION_DIM,
    HISTORY_LENGTH,
    LATENT_DIM,
    MOTION_GOAL_DIM,
    OBS_DIM,
    VISION_COMMAND_DIM,
    VISION_GOAL_DIM,
    DepthEncoder,
    VisualPolicy,
)


def _actor(**kwargs) -> VisualPolicy:
    return VisualPolicy(hidden=(32, 32, 32), **kwargs)


def _inputs(batch: int = 8) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(7)
    history = torch.randn(batch, HISTORY_LENGTH, OBS_DIM, generator=generator)
    motion = torch.randn(batch, MOTION_GOAL_DIM, generator=generator)
    vision = torch.rand(batch, VISION_GOAL_DIM, generator=generator) - 0.5
    return history, torch.cat((motion, vision), dim=-1), {}


def _spec(hidden: list[int] | None = None) -> dict:
    return {
        "policy": {
            "name": "visual",
            "version": 1,
            "config": {"z_dim": LATENT_DIM, "hidden": hidden or [32, 32, 32]},
        }
    }


def _mdp() -> SimpleNamespace:
    return SimpleNamespace(
        obs_dim=OBS_DIM,
        goal_dim=MOTION_GOAL_DIM + VISION_GOAL_DIM,
        history_length=HISTORY_LENGTH,
        codec=SimpleNamespace(action_dim=ACTION_DIM),
    )


def _has_gradient(module: torch.nn.Module) -> bool:
    return any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in module.parameters()
    )


def test_reference_dimensions_and_depth_cnn() -> None:
    actor = VisualPolicy()
    motion = actor.encoders["motion"]
    vision = actor.encoders["vision"]
    assert isinstance(vision, DepthEncoder)
    assert motion[0].in_features == MOTION_GOAL_DIM
    assert motion[-1].out_features == LATENT_DIM
    assert [layer.out_features for layer in motion if isinstance(layer, torch.nn.Linear)] == [
        2048,
        1024,
        512,
        256,
        LATENT_DIM,
    ]
    assert vision.mlp[0].in_features == 128 + VISION_COMMAND_DIM + 930
    assert vision.project.out_features == 128
    assert actor.decoder[0].in_features == LATENT_DIM + 930
    assert actor.decoder[-1].out_features == ACTION_DIM

    convolutions = [layer for layer in vision.cnn if isinstance(layer, torch.nn.Conv2d)]
    assert [(layer.out_channels, layer.stride) for layer in convolutions] == [
        (16, (2, 2)),
        (32, (2, 2)),
        (64, (2, 2)),
    ]
    assert all(isinstance(layer, torch.nn.ELU) for layer in vision.cnn[1::2])


def test_forward_shape_odd_batch_slots_and_bounded_latent() -> None:
    actor = _actor()
    assert actor.slot_ranges(15) == [(0, 8), (8, 15)]
    captured: list[torch.Tensor] = []
    actor.decoder[0].register_forward_pre_hook(lambda _module, args: captured.append(args[0]))

    actions = actor(*_inputs(15))

    assert actions.shape == (15, ACTION_DIM)
    assert actor.auxiliary_loss().shape == (15,)
    assert captured[0].shape == (15, LATENT_DIM + 930)
    assert (captured[0][:, :LATENT_DIM].abs() <= 1.0).all()


def test_slot_routing_isolates_motion_and_vision_goals() -> None:
    actor = _actor().eval()
    history, motion, aux = _inputs()
    actions = actor(history, motion, aux)

    changed_vision = motion.clone()
    changed_vision[:, MOTION_GOAL_DIM:] = torch.rand_like(changed_vision[:, MOTION_GOAL_DIM:])
    vision_actions = actor(history, changed_vision, aux)
    torch.testing.assert_close(actions[:4], vision_actions[:4])
    assert not torch.allclose(actions[4:], vision_actions[4:])

    changed_motion = motion.clone()
    changed_motion[:, :MOTION_GOAL_DIM] = torch.randn_like(changed_motion[:, :MOTION_GOAL_DIM])
    motion_actions = actor(history, changed_motion, aux)
    torch.testing.assert_close(actions[4:], motion_actions[4:])
    assert not torch.allclose(actions[:4], motion_actions[:4])


def test_vision_only_eval_needs_no_motion_encoder() -> None:
    actor = _actor(slot_mix={"vision": 1.0})
    history, motion, aux = _inputs()

    actions = actor(history, motion, aux)

    assert actions.shape == (8, ACTION_DIM)
    assert actor.auxiliary_loss().abs().sum() == 0
    actor.update_normalizers(history[:, -1], None, aux)
    assert actor.goal_normalizers["motion"].count == 0
    actions.sum().backward()
    assert all(parameter.grad is None for parameter in actor.encoders["motion"].parameters())


def test_motion_only_needs_no_vision_goal() -> None:
    actor = _actor(slot_mix={"motion": 1.0})
    history, motion, _aux = _inputs()
    assert actor(history, motion[:, :MOTION_GOAL_DIM], {}).shape == (8, ACTION_DIM)
    assert actor.auxiliary_loss().abs().sum() == 0


def test_only_proprio_and_motion_goal_are_normalized() -> None:
    actor = _actor()
    history, motion, aux = _inputs()
    actor.update_normalizers(history[:, -1], motion, aux)

    assert set(actor.goal_normalizers) == {"motion"}
    assert actor.obs_normalizer.count == 8
    assert actor.goal_normalizers["motion"].count == 4
    assert torch.isfinite(actor.obs_normalizer.mean).all()
    assert torch.isfinite(actor.goal_normalizers["motion"].mean).all()


def test_action_loss_trains_both_encoders_and_shared_decoder() -> None:
    actor = _actor()
    actions = actor(*_inputs())
    actions.square().mean().backward()

    assert _has_gradient(actor.encoders["motion"])
    assert _has_gradient(actor.encoders["vision"])
    assert _has_gradient(actor.decoder)


def test_alignment_is_point_one_mse_and_only_trains_vision() -> None:
    actor = _actor()
    history, motion, aux = _inputs()
    history.requires_grad_(True)
    motion.requires_grad_(True)
    actor(history, motion, aux)

    loss = actor.auxiliary_loss()
    assert loss[:4].abs().sum() == 0
    assert (loss[4:] > 0).all()
    with torch.no_grad():
        vision = actor.encoders["vision"]
        assert isinstance(vision, DepthEncoder)
        normalized_history = actor.obs_normalizer(history)[4:]
        z_vision = torch.tanh(vision(motion[4:, MOTION_GOAL_DIM:], normalized_history))
        normalized_motion = actor.goal_normalizers["motion"](motion[4:, :MOTION_GOAL_DIM])
        z_motion = torch.tanh(actor.encoders["motion"](normalized_motion))
        expected = 0.1 * ((z_vision - z_motion) ** 2).mean(dim=-1)
    torch.testing.assert_close(loss[4:], expected)

    loss.sum().backward()
    assert _has_gradient(vision.cnn)
    assert _has_gradient(vision.mlp)
    assert not _has_gradient(actor.encoders["motion"])
    assert not _has_gradient(actor.decoder)
    assert history.grad is None
    assert motion.grad[:, :MOTION_GOAL_DIM].abs().sum() == 0


def test_eval_disables_alignment() -> None:
    actor = _actor().eval()
    actor(*_inputs())
    assert actor.auxiliary_loss().abs().sum() == 0


def test_slot_mix_validation() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        _actor(slot_mix={"motion": 0.3, "vision": 0.3})
    with pytest.raises(ValueError, match="unknown tasks"):
        _actor(slot_mix={"motion": 1.0, "motoin": 0.0})
    with pytest.raises(ValueError, match="non-negative"):
        _actor(slot_mix={"motion": 1.5, "vision": -0.5})


def test_visual_is_registered_in_model_spec() -> None:
    config = OmegaConf.create({"algo": {"policy_type": "visual"}})
    assert model_spec_from_config(config) == {
        "policy": {
            "name": "visual",
            "version": 1,
            "config": {"z_dim": LATENT_DIM, "hidden": (2048, 1024, 512, 256)},
        }
    }

    actor = actor_factory_for_spec(_spec())(_mdp(), SuperMimicConfig(amp="none", compile=False))
    assert isinstance(actor, VisualPolicy)
    assert actor(*_inputs(3)).shape == (3, ACTION_DIM)


def test_checkpoint_model_spec_and_state_restore_actions() -> None:
    spec = _spec([16, 16])
    actor = actor_factory_for_spec(spec)(_mdp(), SuperMimicConfig(amp="none", compile=False)).eval()
    history, motion, aux = _inputs(5)
    expected = actor(history, motion, aux)
    buffer = io.BytesIO()
    torch.save({"format": 2, "model_spec": spec, "actor": actor.state_dict()}, buffer)
    buffer.seek(0)
    checkpoint = torch.load(buffer, weights_only=True)

    restored_spec = model_spec_from_checkpoint(checkpoint)
    restored = actor_factory_for_spec(restored_spec)(
        _mdp(), SuperMimicConfig(amp="none", compile=False)
    )
    restored.load_state_dict(checkpoint["actor"])
    restored.eval()

    torch.testing.assert_close(restored(history, motion, aux), expected)


def test_muon_still_selects_only_hidden_mlp_matrices() -> None:
    actor = VisualPolicy(hidden=(16, 32, 16))
    expected = {
        id(layer.weight)
        for module in actor.muon_modules
        for layer in [layer for layer in module.modules() if isinstance(layer, torch.nn.Linear)][
            1:-1
        ]
    }
    optimizer = MuonAdam(actor, actor.muon_modules, lr=1e-3, fused=False)

    assert {id(parameter) for parameter in optimizer.muon_parameters} == expected
    assert len(expected) == 6
    assert all(
        id(parameter) not in expected for parameter in actor.encoders["vision"].cnn.parameters()
    )
    assert id(actor.encoders["vision"].project.weight) not in expected
