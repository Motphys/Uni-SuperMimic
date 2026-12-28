import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from unilab.managers import ManagerRng

from unisupermimic_g1.manager_terms import (
    SuperMimicCommand,
    SuperMimicCommandCfg,
    return_sampler_bin_count,
    sample_return_start_frames,
)
from unisupermimic_g1.reset_sampling import ReturnSampler, ReturnSamplerCfg

# max_step_reward 1 with gamma 0.99 gives v_max = 100.


def test_return_sampler_config_is_explicitly_opt_in() -> None:
    default = SuperMimicCommandCfg(motion_files=["motion.csv"], mjcf_path="g1.xml")
    enabled_cfg = ReturnSamplerCfg()
    enabled = SuperMimicCommandCfg(
        motion_files=["motion.csv"], mjcf_path="g1.xml", return_sampler=enabled_cfg
    )
    assert default.return_sampler is None
    assert enabled.return_sampler is enabled_cfg


def _sampler(
    num_envs: int = 1, bin_count: int = 4, frame_count: int = 40, **cfg: Any
) -> ReturnSampler:
    return ReturnSampler(
        ReturnSamplerCfg(**cfg), bin_count, frame_count, num_envs, max_step_reward=1.0
    )


def _step(
    sampler: ReturnSampler,
    frame: int,
    reward: float,
    terminated: bool = False,
    clip_end: bool = False,
    timed_out: bool = False,
) -> torch.Tensor | None:
    count = sampler._frames.shape[0]
    return sampler.record(
        torch.full((count,), frame),
        torch.full((count,), reward),
        torch.full((count,), terminated),
        torch.full((count,), clip_end),
        torch.full((count,), timed_out),
    )


def test_unmeasured_bins_read_v_max_and_sampling_starts_uniform() -> None:
    sampler = _sampler(horizon=1)
    assert torch.equal(sampler.value, torch.full((4,), 100.0))
    weights = _step(sampler, 25, 1.0)
    assert weights is not None
    torch.testing.assert_close(weights, torch.full((4,), 0.25))


def test_record_returns_a_distribution_every_horizon_steps() -> None:
    sampler = _sampler(horizon=3)
    assert _step(sampler, 5, 1.0) is None
    assert _step(sampler, 6, 1.0) is None
    weights = _step(sampler, 7, 1.0)
    assert weights is not None
    assert abs(float(weights.sum()) - 1.0) < 1e-6


def test_sampler_terminal_bootstraps_match_official_semantics() -> None:
    fall = _sampler(horizon=1)
    _step(fall, 5, 0.3, terminated=True)
    assert abs(float(fall.value[0]) - 0.3) < 1e-5

    clip = _sampler(horizon=1)
    clip.value[:] = torch.tensor([20.0, 40.0, 60.0, 80.0])
    _step(clip, 39, 0.3, clip_end=True)
    assert abs(float(clip.value[3]) - (0.3 + 0.99 * 50.0)) < 1e-4

    for flags in ({"timed_out": True}, {}):
        timeout = _sampler(horizon=1)
        timeout.value[1] = 20.0
        _step(timeout, 9, 0.3, **flags)
        assert abs(float(timeout.value[0]) - (0.3 + 0.99 * 20.0)) < 1e-4


def test_returns_discount_back_from_a_fall_and_average_per_episode_visit() -> None:
    sampler = _sampler(horizon=3)
    _step(sampler, 0, 1.0)
    _step(sampler, 1, 1.0)
    _step(sampler, 2, 1.0, terminated=True)
    expected = (1 + 0.99 * (1 + 0.99) + (1 + 0.99) + 1) / 3
    assert abs(float(sampler.value[0]) - expected) < 1e-5

    split = _sampler(horizon=2)
    _step(split, 0, 1.0, terminated=True)
    _step(split, 1, 0.5, terminated=True)
    assert float(split.count[0]) == 2.0
    assert abs(float(split.value[0]) - 0.75) < 1e-6


def test_value_is_exact_mean_up_to_memory_then_uses_bounded_history_weight() -> None:
    sampler = _sampler(horizon=1, memory=4)
    for reward in (1.0, 2.0, 3.0, 4.0):
        _step(sampler, 5, reward, terminated=True)
    assert abs(float(sampler.value[0]) - 2.5) < 1e-6
    _step(sampler, 5, 9.0, terminated=True)
    assert abs(float(sampler.value[0]) - (2.5 + (9.0 - 2.5) / 5)) < 1e-6
    _step(sampler, 5, 9.0, terminated=True)
    assert float(sampler.count[0]) == 5.0


def test_focus_concentrates_on_low_return() -> None:
    sampler = _sampler(horizon=1, explore=0.0, keep=0.0)
    sampler.value[1] = 70.0
    weights = _step(sampler, 25, 1.0)
    assert weights is not None
    ratio = float(weights[1] / weights[0])
    assert abs(ratio - math.exp(25 * 0.3)) / math.exp(7.5) < 1e-3


def test_keep_holds_solved_hard_part_and_ignores_thin_uniform_focus() -> None:
    sampler = _sampler(horizon=1, bin_count=64, frame_count=640, keep=0.1)
    sampler.value[10:12] = 0.0
    _step(sampler, 600, 1.0)
    sampler.value[10:12] = 100.0
    weights = _step(sampler, 600, 1.0)
    assert weights is not None
    explore_and_focus = 0.5 / 64 + 0.4 / 64
    assert abs(float(weights.sum()) - 1.0) < 1e-6
    assert float(weights[10:12].sum()) - 2 * explore_and_focus > 0.09
    assert abs(float(weights[30]) - explore_and_focus) < 1e-4

    thin = _sampler(horizon=1, bin_count=1000, frame_count=10000, keep=0.1)
    thin.value[7] = 0.0
    _step(thin, 9000, 1.0)
    thin.value[7] = 100.0
    for _ in range(50):
        thin_weights = _step(thin, 9000, 1.0)
    assert thin_weights is not None
    assert float(thin.effort.sum() - thin.effort[7]) < 0.06
    assert float(thin_weights[7]) - (0.9 / 1000) > 0.09


def test_official_golden_stream() -> None:
    sampler = _sampler(num_envs=4, bin_count=16, frame_count=160)
    generator = torch.Generator().manual_seed(99)
    weights = None
    for _ in range(60):
        frames = torch.randint(0, 160, (4,), generator=generator)
        rewards = torch.rand(4, generator=generator)
        terminated = torch.rand(4, generator=generator) < 0.15
        clip_end = (torch.rand(4, generator=generator) < 0.05) & ~terminated
        timed_out = (torch.rand(4, generator=generator) < 0.05) & ~terminated & ~clip_end
        output = sampler.record(frames, rewards, terminated, clip_end, timed_out)
        if output is not None:
            weights = output
    assert weights is not None
    torch.testing.assert_close(weights, torch.tensor(GOLDEN), atol=1e-6, rtol=1.3e-6)


def test_external_bin_to_frame_mapping_is_global_and_excludes_high_endpoint() -> None:
    frame_count = 101
    bin_count = return_sampler_bin_count(frame_count)
    assert bin_count == int(frame_count // (0.2 / 0.02)) + 1
    total = frame_count - 1
    for bin_id in range(bin_count):
        probabilities = torch.zeros(bin_count)
        probabilities[bin_id] = 1.0
        frames, bins = sample_return_start_frames(
            frame_count,
            probabilities,
            512,
            ManagerRng.seeded(100 + bin_id),
        )
        low = bin_id * total // bin_count
        high = (bin_id + 1) * total // bin_count
        assert bool((bins == bin_id).all())
        assert bool((frames >= low).all())
        assert bool((frames < high).all())
    assert high == frame_count - 1
    assert int(frames.max()) < frame_count - 1


class _RecordingSampler:
    def __init__(self) -> None:
        self.calls: list[tuple[torch.Tensor, ...]] = []
        self.output: torch.Tensor | None = torch.tensor([0.1, 0.2, 0.3, 0.4])

    def record(self, *values: torch.Tensor) -> torch.Tensor | None:
        self.calls.append(tuple(value.clone() for value in values))
        return self.output


class _TerminationManager:
    def __init__(self) -> None:
        # Rows 1 and 2 overlap a hard criterion with timeout/clip-end;
        # truncation wins, matching the official runner feed.
        self.terminated = torch.tensor([True, True, True, False])
        self.time_outs = torch.tensor([False, True, True, True])


def _return_command() -> tuple[SuperMimicCommand, _RecordingSampler]:
    command = object.__new__(SuperMimicCommand)
    sampler = _RecordingSampler()
    command._return_sampler = sampler
    command._return_distribution = torch.full((4,), 0.25)
    command._pending_return_distribution = torch.empty(4)
    command._return_distribution_pending = False
    command.gamma = 0.99
    command.ep_step = torch.zeros(4, dtype=torch.int64)
    command.ep_disc_ret = torch.zeros(4)
    command.ep_ret = torch.zeros(4)
    command.f = torch.tensor([3, 13, 23, 33])
    clip_id = torch.arange(40) // 10
    command.motion = SimpleNamespace(
        clip_id=clip_id,
        clip_end=torch.tensor([9, 19, 24, 39]),
    )
    command.a_prev = torch.zeros(4, 29)
    command.eval_mode = False
    command.exam_mask = torch.zeros(4, dtype=torch.bool)
    command.start_bin = torch.arange(4)
    command.bin_G = torch.arange(4, dtype=torch.float32)
    command.last_episode_stats = {}
    command._exam_margin = False
    command._env = SimpleNamespace(
        reward_buf=torch.tensor([0.1, 0.2, 0.3, 0.4]),
        action_manager=SimpleNamespace(action=torch.ones(4, 29)),
        termination_manager=_TerminationManager(),
        reset_buf=torch.tensor([True, True, True, True]),
    )
    return command, sampler


def test_command_records_pre_step_frames_mutually_exclusive_causes_and_delays_publish() -> None:
    command, sampler = _return_command()
    original_bin_g = command.bin_G.clone()

    command._update_command()

    frames, rewards, terminated, clip_end, timed_out = sampler.calls[0]
    assert frames.tolist() == [3, 13, 23, 33]
    torch.testing.assert_close(rewards, torch.tensor([0.1, 0.2, 0.3, 0.4]))
    assert terminated.tolist() == [True, False, False, False]
    assert clip_end.tolist() == [False, False, True, False]
    assert timed_out.tolist() == [False, True, False, True]
    torch.testing.assert_close(command._return_distribution, torch.full((4,), 0.25))
    assert command._return_distribution_pending
    torch.testing.assert_close(command.bin_G, original_bin_g)
    assert set(command.last_episode_stats) == {"ep_len", "ep_ret_norm"}

    sampler.output = None
    command._update_command()
    torch.testing.assert_close(command._return_distribution, torch.tensor([0.1, 0.2, 0.3, 0.4]))
    assert not command._return_distribution_pending


def test_exam_activation_fails_closed_with_return_sampler() -> None:
    command = object.__new__(SuperMimicCommand)
    command._return_sampler = object()
    with pytest.raises(RuntimeError, match="exam rows must not enter ReturnSampler"):
        command.activate_exam_worlds(1)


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
    0.0331141,
    0.03324675,
    0.05272575,
    0.05815605,
    0.03189738,
    0.0314665,
    0.13254566,
]
