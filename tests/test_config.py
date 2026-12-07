"""Configuration validation of ``SuperMimicConfig`` and ``RunConfig``."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace

import pytest
import torch

from unisupermimic import RunConfig, SuperMimicConfig

DEFAULTS = {
    "buffer_steps": 1000,
    "utd": 0.4,
    "horizon": 32,
    "z_dim": 32,
    "wm_hidden": (2048, 2048, 2048),
    "policy_hidden": (2048, 1024, 512, 256),
    "critic_hidden": (256, 128),
    "wm_window": 8,
    "wm_batches": 10,
    "wm_batch": 2048,
    "pi_batch": 4096,
    "lr": 4e-4,
    "lr_schedule": "cosine",
    "lr_decay_iters": 250_000,
    "lr_anneal_start": 0,
    "lr_min": None,
    "pi_opt": "muon",
    "wm_opt": "muon",
    "no_sync": True,
    "pi_ema": 0.0,
    "gamma": 0.99,
    "lam": 0.95,
    "critic_epochs": 5,
    "critic_minibatches": 4,
    "no_critic": False,
    "normalize_values": True,
    "activation_checkpointing": False,
    "geometry_batch": 0,
    "median_grad_cap": 0.0,
    "factored_critic": False,
    "critic_replay_slots": 1,
    "critic_target_tau": 0.0,
    "failure_weight": 0.0,
    "failure_gamma": 0.995,
    "failure_window": 16,
    "real_value_weight": 0.0,
    "real_value_window": 8,
    "sobolev_weight": 0.0,
    "sobolev_min_survival": 0.1,
    "sobolev_cap": 16_384,
    "error_reset_weight": 0.0,
    "prioritized_starts": False,
    "priority_bins": 32,
    "priority_warmup": 100,
    "priority_uniform": 0.25,
    "priority_beta": 0.5,
    "idm_prior": False,
    "idm_steps": 2000,
    "idm_lr": 1e-3,
    "idm_window": 192,
    "fail_penalty": 0.0,
    "warmup_steps": 0,
    "wm_only_iterations": 0,
    "action_noise_std": 0.0,
    "action_clip": 20.0,
    "critic_update": "auto",
    "exam_start_iter": 0,
    "exam_frac": 0.0,
    "exam_share_ramp": 0.0,
    "exam_ramp_iters": 2500,
    "exam_margin": False,
    "exam_clip_window": 250,
    "frontier_frac": 0.5,
    "fail_ema": 0.7,
    "amp": "bf16",
    "compile": True,
    "wm_graph": None,
    "policy_graph": None,
    "optimizer_graph": None,
    "collect_graph": None,
    "stats_on_device": None,
    "inductor_cpp_wrapper": False,
}


def test_defaults_are_the_validated_recipe_and_the_config_is_frozen() -> None:
    config = SuperMimicConfig()
    assert {field.name: getattr(config, field.name) for field in fields(config)} == DEFAULTS
    assert config.amp_dtype is torch.bfloat16
    assert SuperMimicConfig(amp="none").amp_dtype is None
    with pytest.raises(FrozenInstanceError):
        config.lr = 1e-3  # type: ignore[misc]
    # Task-side quantities are not learner settings.
    assert not {
        "goal_frames",
        "hist",
        "wm_structured",
        "test_hidden_dims",
        "iterations",
        "seed",
    } & {field.name for field in fields(config)}


def test_shape_fields_list_what_changes_a_network_or_the_policy_io() -> None:
    assert SuperMimicConfig.shape_fields() == (
        "z_dim",
        "wm_hidden",
        "policy_hidden",
        "critic_hidden",
        "factored_critic",
        "wm_window",
        "horizon",
        "amp",
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"amp": "fp16"}, "amp must be one of"),
        ({"pi_opt": "sgd"}, "pi_opt must be one of"),
        ({"wm_opt": "lion"}, "wm_opt must be one of"),
        ({"lr_schedule": "linear"}, "lr_schedule must be one of"),
        ({"critic_update": "compiled"}, "critic_update must be one of"),
        ({"buffer_steps": 0}, "buffer_steps must be a positive int"),
        ({"horizon": True}, "horizon must be a positive int"),
        ({"wm_batches": 1.5}, "wm_batches must be a positive int"),
        ({"utd": 0.0}, "utd must be positive"),
        ({"warmup_steps": -1}, "warmup_steps must be a non-negative int"),
        ({"wm_only_iterations": 1.0}, "wm_only_iterations must be a non-negative int"),
        ({"exam_start_iter": -5}, "exam_start_iter must be a non-negative int"),
        ({"pi_ema": 1.0}, "pi_ema must be in"),
        ({"action_noise_std": -0.1}, "action_noise_std must be non-negative"),
        ({"action_clip": 0.0}, "action_clip must be positive or None"),
        ({"wm_hidden": ()}, "wm_hidden must be a non-empty tuple"),
        ({"policy_hidden": (64, 0)}, "policy_hidden must be a non-empty tuple"),
        ({"critic_hidden": (8, True)}, "critic_hidden must be a non-empty tuple"),
        ({"exam_frac": 0.5}, "pi_ema > 0"),
        ({"exam_frac": 2.0, "pi_ema": 0.9}, "exam_frac must be in"),
        ({"exam_frac": 0.5, "pi_ema": 0.9, "exam_share_ramp": 1.0}, "exam_share_ramp"),
        (
            {"exam_frac": 0.5, "pi_ema": 0.9, "exam_share_ramp": 0.8, "exam_ramp_iters": 0},
            "exam_ramp_iters must be positive",
        ),
        ({"exam_margin": True}, "exam_margin requires exam_frac"),
        (
            {"exam_frac": 0.5, "pi_ema": 0.9, "exam_margin": True, "frontier_frac": 1.5},
            "frontier_frac must be in",
        ),
        (
            {"exam_frac": 0.5, "pi_ema": 0.9, "exam_margin": True, "fail_ema": 1.0},
            "fail_ema must be in",
        ),
        (
            {"exam_frac": 0.5, "pi_ema": 0.9, "exam_margin": True, "exam_clip_window": 0},
            "exam_clip_window must be positive",
        ),
    ],
)
def test_invalid_settings_are_rejected(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        SuperMimicConfig(**overrides)


def test_valid_non_default_settings_are_accepted() -> None:
    config = SuperMimicConfig(
        amp="none",
        pi_opt="adam",
        wm_opt="adam",
        lr_schedule="constant",
        normalize_values=False,
        warmup_steps=64,
        wm_only_iterations=100,
        action_noise_std=0.1,
        action_clip=None,
        exam_frac=0.25,
        pi_ema=0.995,
        exam_share_ramp=0.9,
        exam_ramp_iters=50,
        exam_margin=True,
    )
    assert replace(config, lr=1e-3).lr == 1e-3


def test_run_config_controls_the_loop() -> None:
    run = RunConfig(iterations=8000)
    assert (run.log_every, run.checkpoint_every) == (50, 2000)
    with pytest.raises(ValueError, match="iterations must be positive"):
        RunConfig(iterations=0)
    with pytest.raises(ValueError, match="log_every must be positive"):
        RunConfig(iterations=1, log_every=0)
    with pytest.raises(ValueError, match="checkpoint_every must be positive"):
        RunConfig(iterations=1, checkpoint_every=-1)
