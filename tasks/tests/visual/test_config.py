import pytest

from unisupermimic_g1.visual.config import (
    DEFAULT_PARKOUR16_ITERATIONS,
    VisualParkourConfig,
    iterations_for_vector_steps,
    scheduled_update_count,
    vector_steps_for_iterations,
    visual_utd,
)
from unisupermimic_g1.visual.scripts.train import build_visual_algorithm


def test_reference_timing_defaults():
    config = VisualParkourConfig()
    assert config.sim_dt * config.decimation == config.control_dt
    assert config.history_length == 10
    assert config.latent_bc_weight == 0.1


def test_visual_utd_counts_world_model_transitions():
    config = VisualParkourConfig()
    assert visual_utd(4096, config) == pytest.approx(0.4)


def test_visual_algorithm_uses_effective_window_in_learner_contract():
    class FakeEnv:
        num_envs = 4096

    algorithm, accounting = build_visual_algorithm(FakeEnv(), VisualParkourConfig())
    assert algorithm.wm_window == 8
    assert algorithm.utd == pytest.approx(0.4)
    assert algorithm.collect_once_per_iteration is True
    assert algorithm.wm_hidden == (2048, 2048, 2048)
    assert algorithm.policy_hidden == (2048, 1024, 512, 256)
    assert algorithm.critic_hidden == (256, 128)
    assert (algorithm.wm_batches, algorithm.wm_batch, algorithm.pi_batch) == (10, 2048, 4096)
    assert algorithm.horizon == 32
    assert (algorithm.gamma, algorithm.lam, algorithm.lr) == (0.99, 0.95, 2.0e-4)
    assert algorithm.action_noise_std == 0.1
    assert algorithm.action_clip is None
    assert algorithm.lr_schedule == "constant"
    assert algorithm.amp == "none"
    assert accounting["num_envs"] == 4096


def test_official_iteration_budget_uses_one_vector_step_per_iteration():
    assert DEFAULT_PARKOUR16_ITERATIONS == 100_001
    assert (
        vector_steps_for_iterations(
            DEFAULT_PARKOUR16_ITERATIONS, 0.4, collect_once_per_iteration=True
        )
        == DEFAULT_PARKOUR16_ITERATIONS
    )
    assert (
        scheduled_update_count(DEFAULT_PARKOUR16_ITERATIONS, 0.4, collect_once_per_iteration=True)
        == 40_001
    )


def test_vector_step_accounting_matches_fractional_accumulator():
    assert iterations_for_vector_steps(90_000, 0.4) == 36_000
    assert vector_steps_for_iterations(1, 0.4) == 2
    assert vector_steps_for_iterations(1, 0.6) == 1
    assert iterations_for_vector_steps(50, 0.4, collect_once_per_iteration=True) == 50
