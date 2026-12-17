"""Tests for return-based SuperVisualMimic reset sampling."""

from __future__ import annotations

import math

import torch

from unisupermimic_g1.visual.reset_sampling import ReturnSampler, ReturnSamplerCfg


def _sampler(
    num_envs: int = 1,
    bin_count: int = 4,
    frame_count: int = 40,
    device: str | torch.device = "cpu",
    **cfg: object,
) -> ReturnSampler:
    return ReturnSampler(
        ReturnSamplerCfg(**cfg),  # type: ignore[arg-type]
        bin_count,
        frame_count,
        num_envs,
        max_step_reward=1.0,
        device=device,
    )


def _step(
    sampler: ReturnSampler,
    frame: int,
    reward: float,
    terminated: bool = False,
    clip_end: bool = False,
    timed_out: bool = False,
) -> torch.Tensor | None:
    num_envs = sampler._frames.shape[0]
    return sampler.update(
        torch.full((num_envs,), frame),
        torch.full((num_envs,), reward),
        torch.full((num_envs,), terminated),
        torch.full((num_envs,), clip_end),
        torch.full((num_envs,), timed_out),
    )


def test_unmeasured_bins_and_initial_distribution_are_uniform() -> None:
    sampler = _sampler(horizon=1)
    assert torch.equal(sampler.value, torch.full((4,), 100.0))
    assert torch.equal(sampler.probabilities(), torch.full((4,), 0.25))
    weights = _step(sampler, 25, 1.0)
    assert weights is not None
    assert torch.allclose(weights, torch.full((4,), 0.25))


def test_default_update_horizon_is_twenty_steps() -> None:
    sampler = _sampler()
    assert sampler.cfg.horizon == 20
    assert sampler.cfg.memory == 256
    for _ in range(19):
        assert _step(sampler, 5, 1.0) is None
    weights = _step(sampler, 5, 1.0)
    assert weights is not None
    assert torch.allclose(weights.sum(), torch.tensor(1.0))


def test_fall_stops_after_its_own_reward() -> None:
    sampler = _sampler(horizon=1)
    _step(sampler, 5, 0.3, terminated=True)
    assert torch.allclose(sampler.value[0], torch.tensor(0.3), atol=1e-6)


def test_clip_end_bootstraps_from_mean_value() -> None:
    sampler = _sampler(horizon=1)
    sampler.value[:] = torch.tensor([20.0, 40.0, 60.0, 80.0])
    _step(sampler, 39, 0.3, clip_end=True)
    assert torch.allclose(sampler.value[3], torch.tensor(0.3 + 0.99 * 50.0))


def test_time_out_and_buffer_end_bootstrap_from_next_bin() -> None:
    for timed_out in (False, True):
        sampler = _sampler(horizon=1)
        sampler.value[1] = 20.0
        _step(sampler, 9, 0.3, timed_out=timed_out)
        expected = torch.tensor(0.3 + 0.99 * 20.0)
        assert torch.allclose(sampler.value[0], expected)


def test_returns_discount_back_from_fall() -> None:
    sampler = _sampler(horizon=3)
    _step(sampler, 0, 1.0)
    _step(sampler, 1, 1.0)
    _step(sampler, 2, 1.0, terminated=True)
    expected = (1 + 0.99 * (1 + 0.99) + (1 + 0.99) + 1) / 3
    assert torch.allclose(sampler.value[0], torch.tensor(expected))


def test_same_episode_and_bin_visits_form_one_mean_sample() -> None:
    sampler = _sampler(horizon=3)
    _step(sampler, 0, 1.0)
    _step(sampler, 1, 0.0)
    _step(sampler, 9, 1.0, terminated=True)
    assert torch.equal(sampler.count, torch.tensor([1.0, 0.0, 0.0, 0.0]))
    expected = (1.0 + 0.99**2 + 0.99 + 1.0) / 3
    assert torch.allclose(sampler.value[0], torch.tensor(expected))


def test_episodes_split_samples_for_the_same_bin() -> None:
    sampler = _sampler(horizon=2)
    _step(sampler, 0, 1.0, terminated=True)
    _step(sampler, 1, 0.5, terminated=True)
    assert torch.equal(sampler.count[0], torch.tensor(2.0))
    assert torch.allclose(sampler.value[0], torch.tensor(0.75))


def test_value_is_exact_mean_up_to_memory_then_bounded_history() -> None:
    sampler = _sampler(horizon=1, memory=4)
    for reward in (1.0, 2.0, 3.0, 4.0):
        _step(sampler, 5, reward, terminated=True)
    assert torch.allclose(sampler.value[0], torch.tensor(2.5))
    _step(sampler, 5, 9.0, terminated=True)
    assert torch.allclose(sampler.value[0], torch.tensor(2.5 + (9.0 - 2.5) / 5))
    _step(sampler, 5, 9.0, terminated=True)
    assert torch.equal(sampler.count[0], torch.tensor(5.0))


def test_focus_concentrates_on_low_return() -> None:
    sampler = _sampler(horizon=1, explore=0.0, keep=0.0)
    sampler.value[1] = 70.0
    weights = _step(sampler, 25, 1.0)
    assert weights is not None
    ratio = weights[1] / weights[0]
    assert math.isclose(float(ratio), math.exp(25 * 0.3), rel_tol=1e-5)


def test_keep_uses_cumulative_focus_square_not_current_focus_or_ema() -> None:
    sampler = _sampler(horizon=1)
    sampler.value[1] = 0.0
    first = _step(sampler, 25, 1.0)
    assert first is not None
    focus = torch.softmax(-25.0 * sampler.value / sampler.v_max, dim=0)
    expected_effort = focus.double().square()
    assert torch.allclose(sampler.effort, expected_effort)

    effort_before_reads = sampler.effort.clone()
    probabilities_before_reads = sampler.probabilities().clone()
    for _ in range(3):
        assert torch.equal(sampler.probabilities(), probabilities_before_reads)
    assert torch.equal(sampler.effort, effort_before_reads)

    sampler.value.fill_(100.0)
    second = _step(sampler, 25, 1.0)
    assert second is not None
    expected_effort += torch.full_like(expected_effort, 0.25**2)
    expected = 0.5 / 4 + 0.4 / 4 + 0.1 * (expected_effort / expected_effort.sum()).float()
    assert torch.allclose(sampler.effort, expected_effort)
    assert torch.allclose(second, expected)
    assert second[1] > 0.9 / 4


def test_probability_cache_has_stable_device_storage() -> None:
    sampler = _sampler(horizon=1, device=torch.device("cpu"))
    probabilities = sampler.probabilities()
    address = probabilities.data_ptr()
    state = (
        sampler.value,
        sampler.count,
        sampler.effort,
        sampler._frames,
        sampler._rewards,
        sampler._terminated,
        sampler._clip_end,
        sampler._timed_out,
        probabilities,
    )
    assert all(tensor.device.type == "cpu" for tensor in state)
    _step(sampler, 5, 1.0, terminated=True)
    assert sampler.probabilities() is probabilities
    assert sampler.probabilities().data_ptr() == address


def test_golden_stream() -> None:
    sampler = _sampler(num_envs=4, bin_count=16, frame_count=160)
    generator = torch.Generator().manual_seed(99)
    weights = None
    for _ in range(60):
        frames = torch.randint(0, 160, (4,), generator=generator)
        rewards = torch.rand(4, generator=generator)
        terminated = torch.rand(4, generator=generator) < 0.15
        clip_end = (torch.rand(4, generator=generator) < 0.05) & ~terminated
        timed_out = (torch.rand(4, generator=generator) < 0.05) & ~terminated & ~clip_end
        output = sampler.update(frames, rewards, terminated, clip_end, timed_out)
        if output is not None:
            weights = output
    assert weights is not None
    assert torch.allclose(weights, torch.tensor(GOLDEN), atol=1e-6)


GOLDEN = [
    0.03130187,
    0.03134733,
    0.03201599,
    0.03608831,
    0.04007206,
    0.31132525,
    0.03760373,
    0.03675647,
    0.07033682,
    0.03311410,
    0.03324675,
    0.05272575,
    0.05815605,
    0.03189738,
    0.03146650,
    0.13254566,
]
