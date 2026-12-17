"""Return-based RSI reset sampling for the visual motion command."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ReturnSamplerCfg:
    """Return measurement and reset-mixture settings."""

    gamma: float = 0.99
    """Discount of the measured return; sets v_max = max_step_reward / (1 - gamma)."""
    horizon: int = 20
    """Steps per update, bootstrapped from the value at the end of the window."""
    memory: int = 256
    """Maximum weight of earlier samples in each bin's running mean."""
    steepness: float = 25.0
    """Softmax gain on V / v_max."""
    explore: float = 0.5
    """Share of resets spread uniformly over all bins."""
    keep: float = 0.1
    """Share proportional to each bin's cumulative squared focus."""


class ReturnSampler:
    """Measure per-bin returns on device and publish normalized reset probabilities.

    ``update`` consumes one pre-step frame and transition per environment. Every
    ``horizon`` calls it refreshes the distribution. ``probabilities`` is a read-only
    access to that cached distribution, suitable for categorical bin sampling during
    ``VisualCommand.reset``; repeated reset reads do not alter the sampling state.
    """

    def __init__(
        self,
        cfg: ReturnSamplerCfg,
        bin_count: int,
        frame_count: int,
        num_envs: int,
        max_step_reward: float,
        device: str | torch.device = "cpu",
    ) -> None:
        assert 0.0 < cfg.gamma < 1.0, f"gamma must be in (0, 1), got {cfg.gamma}"
        assert cfg.explore + cfg.keep < 1.0, "explore + keep must leave room for focus"
        self.cfg = cfg
        self.bin_count = bin_count
        self.frame_count = frame_count
        self.v_max = max_step_reward / (1.0 - cfg.gamma)
        self.value = torch.full((bin_count,), self.v_max, device=device)
        self.count = torch.zeros(bin_count, device=device)
        self.effort = torch.zeros(bin_count, dtype=torch.float64, device=device)
        self._probabilities = torch.full(
            (bin_count,), 1.0 / bin_count, dtype=self.value.dtype, device=device
        )
        shape = (num_envs, cfg.horizon)
        self._frames = torch.zeros(shape, dtype=torch.long, device=device)
        self._rewards = torch.zeros(shape, device=device)
        self._terminated = torch.zeros(shape, dtype=torch.bool, device=device)
        self._clip_end = torch.zeros(shape, dtype=torch.bool, device=device)
        self._timed_out = torch.zeros(shape, dtype=torch.bool, device=device)
        self._step = 0

    def _bins(self, frames: torch.Tensor) -> torch.Tensor:
        return frames * self.bin_count // self.frame_count

    def update(
        self,
        frames: torch.Tensor,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
        clip_end: torch.Tensor,
        timed_out: torch.Tensor,
    ) -> torch.Tensor | None:
        """Buffer one env step and return new probabilities every ``horizon`` steps.

        A fall terminates and bootstraps from zero. Reaching the clip's last frame
        and a time-out truncate, bootstrapping respectively from the mean bin value
        and the value of the next frame's bin.
        """
        col = self._step
        self._frames[:, col] = frames
        self._rewards[:, col] = rewards
        self._terminated[:, col] = terminated
        self._clip_end[:, col] = clip_end
        self._timed_out[:, col] = timed_out
        self._step += 1
        if self._step < self.cfg.horizon:
            return None
        self._step = 0
        self._update_values()
        self._probabilities.copy_(self._distribution())
        return self._probabilities

    def probabilities(self) -> torch.Tensor:
        """Return the cached bin distribution without changing cumulative effort."""
        return self._probabilities

    def _dones(self) -> torch.Tensor:
        return self._terminated | self._clip_end | self._timed_out

    def _returns(self) -> torch.Tensor:
        gamma = self.cfg.gamma
        rewards = self._rewards
        next_frames = (self._frames + 1).clamp(max=self.frame_count - 1)
        next_value = torch.where(
            self._terminated,
            0.0,
            torch.where(self._clip_end, self.value.mean(), self.value[self._bins(next_frames)]),
        )
        dones = self._dones()
        returns = torch.empty_like(rewards)
        next_return = next_value[:, -1]
        for t in reversed(range(self.cfg.horizon)):
            next_return = torch.where(dones[:, t], next_value[:, t], next_return)
            returns[:, t] = rewards[:, t] + gamma * next_return
            next_return = returns[:, t]
        return returns

    def _update_values(self) -> None:
        returns = self._returns()
        dones = self._dones()
        num_envs, horizon = dones.shape
        episode = torch.cumsum(dones.long(), dim=1) - dones.long()
        envs = torch.arange(num_envs, device=dones.device).unsqueeze(1)
        key = (envs * horizon + episode) * self.bin_count + self._bins(self._frames)
        keys, inverse, visits = torch.unique(
            key.reshape(-1), return_inverse=True, return_counts=True
        )
        samples = torch.zeros(keys.numel(), device=returns.device)
        samples.scatter_add_(0, inverse, returns.reshape(-1))
        samples /= visits
        bins = keys % self.bin_count
        new = torch.zeros_like(self.count).scatter_add_(0, bins, torch.ones_like(samples))
        total = torch.zeros_like(self.value).scatter_add_(0, bins, samples)
        self.count = self.count.clamp(max=self.cfg.memory) + new
        self.value = torch.where(
            new > 0, self.value + (total - new * self.value) / self.count, self.value
        )

    def _distribution(self) -> torch.Tensor:
        cfg = self.cfg
        focus = torch.softmax(-cfg.steepness * self.value / self.v_max, dim=0)
        self.effort += focus.double().square()
        keep = (self.effort / self.effort.sum()).float()
        explore = cfg.explore / self.bin_count
        return explore + (1.0 - cfg.explore - cfg.keep) * focus + cfg.keep * keep


__all__ = ["ReturnSampler", "ReturnSamplerCfg"]
