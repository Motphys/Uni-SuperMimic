"""Policy architecture registration, candidate construction and checkpoint decoding tests."""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from unisupermimic import FloatingBaseCodec, JointTokenPolicy, Policy, SuperMimicConfig
from unisupermimic_g1.architectures import (
    POLICY_ARCHITECTURES,
    PolicyArchitecture,
    actor_factory_for_spec,
    model_spec_from_checkpoint,
    model_spec_from_config,
    register_architecture,
)


def _mdp():
    return SimpleNamespace(
        obs_dim=6,
        goal_dim=6,
        goal_frames=2,
        history_length=2,
        codec=FloatingBaseCodec(2),
    )


def _spec(name, config):
    return {"policy": {"name": name, "version": 1, "config": config}}


def test_multiple_candidates_use_the_same_factory_contract() -> None:
    candidates = [
        (_spec("mlp", {"z_dim": 4, "hidden": [8, 8]}), Policy),
        (_spec("joint", {"dim": 8, "heads": 2, "ff_dim": 16}), JointTokenPolicy),
    ]
    for spec, expected_type in candidates:
        actor = actor_factory_for_spec(spec)(_mdp(), SuperMimicConfig(amp="none"))
        assert isinstance(actor, expected_type)
        action = actor(torch.randn(3, 2, 6), torch.randn(3, 6))
        assert action.shape == (3, 2)
        assert model_spec_from_checkpoint({"format": 2, "model_spec": spec}) == spec


def test_config_snapshot_contains_the_resolved_architecture() -> None:
    cfg = OmegaConf.create(
        {"algo": {"policy_type": "joint", "joint_dim": 192, "joint_heads": 4, "joint_ff_dim": 384}}
    )
    assert model_spec_from_config(cfg) == _spec("joint", {"dim": 192, "heads": 4, "ff_dim": 384})


def test_downstream_candidate_registration_uses_the_same_contract() -> None:
    def build(mdp, config, spec):
        return Policy(
            mdp.obs_dim,
            mdp.goal_dim,
            mdp.codec.action_dim,
            hist=mdp.history_length,
            z_dim=int(spec["z_dim"]),
            hidden=tuple(spec["hidden"]),
            amp_dtype=config.amp_dtype,
            no_sync=config.no_sync,
        )

    architecture = PolicyArchitecture(version=1, algo_fields={}, build=build)
    register_architecture("test_candidate", architecture)
    try:
        spec = _spec("test_candidate", {"z_dim": 4, "hidden": [8]})
        actor = actor_factory_for_spec(spec)(_mdp(), SuperMimicConfig(amp="none"))
        assert isinstance(actor, Policy)
        assert model_spec_from_checkpoint({"format": 2, "model_spec": spec}) == spec
        with pytest.raises(ValueError, match="already registered"):
            register_architecture("test_candidate", architecture)
    finally:
        POLICY_ARCHITECTURES.pop("test_candidate")


def test_unknown_names_and_versions_fail_closed() -> None:
    with pytest.raises(ValueError, match="Unknown policy architecture"):
        actor_factory_for_spec(_spec("not-an-mlp", {}))
    with pytest.raises(ValueError, match="Unsupported joint architecture version"):
        actor_factory_for_spec({"policy": {"name": "joint", "version": 2, "config": {}}})
    with pytest.raises(ValueError, match="Unknown policy architecture"):
        model_spec_from_checkpoint({"format": 2, "config": {"policy_type": "not-an-mlp"}})


def test_legacy_joint_checkpoint_uses_the_same_registry() -> None:
    checkpoint = {
        "format": 2,
        "config": {
            "policy_type": "joint",
            "joint_dim": 8,
            "joint_heads": 2,
            "joint_ff_dim": 16,
        },
    }
    assert model_spec_from_checkpoint(checkpoint) == _spec(
        "joint", {"dim": 8, "heads": 2, "ff_dim": 16}
    )
