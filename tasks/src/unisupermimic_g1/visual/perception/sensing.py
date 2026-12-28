"""Lagged sensor history with episode-fixed camera noise."""

from __future__ import annotations

import torch

from .depth_noise import EPISODE_NOISE_DIM


class SensorHistory:
    """Maintain detached root/joint windows and per-episode noise on device."""

    def __init__(self, lag: tuple[int, int] = (3, 4), noise_dim: int = EPISODE_NOISE_DIM):
        low, high = lag
        if low < 0 or high < low:
            raise ValueError("lag must satisfy 0 <= low <= high")
        if noise_dim < 0:
            raise ValueError("noise_dim must be non-negative")
        self.lag = lag
        self.noise_dim = noise_dim
        self._aux: torch.Tensor | None = None
        self._joints: torch.Tensor | None = None
        self._noise: torch.Tensor | None = None

    @property
    def max_lag(self) -> int:
        return self.lag[1]

    def begin(self, aux_state: torch.Tensor, joint_pos: torch.Tensor) -> None:
        """Initialize a new batch from ``(B,7)`` root state and ``(B,J)`` joints."""
        if aux_state.ndim != 2 or aux_state.shape[-1] != 7 or joint_pos.ndim != 2:
            raise ValueError("expected aux_state (B,7) and joint_pos (B,J)")
        keep = self.max_lag + 1
        self._aux = aux_state.detach()[:, None].expand(-1, keep, -1).clone()
        self._joints = joint_pos.detach()[:, None].expand(-1, keep, -1).clone()
        self._noise = torch.empty(
            aux_state.shape[0], self.noise_dim, device=aux_state.device
        ).uniform_(-1.0, 1.0)

    def advance(
        self,
        aux_state: torch.Tensor,
        joint_pos: torch.Tensor,
        restarted: torch.Tensor | None = None,
    ) -> None:
        """Append one physics sample and optionally collapse restarted rows."""
        self._validate_sample(aux_state, joint_pos)
        assert self._aux is not None and self._joints is not None
        aux_state, joint_pos = aux_state.detach(), joint_pos.detach()
        self._aux.copy_(torch.roll(self._aux, shifts=-1, dims=1))
        self._joints.copy_(torch.roll(self._joints, shifts=-1, dims=1))
        self._aux[:, -1].copy_(aux_state)
        self._joints[:, -1].copy_(joint_pos)
        if restarted is not None:
            self.reset(aux_state, joint_pos, restarted)

    def reset(
        self, aux_state: torch.Tensor, joint_pos: torch.Tensor, restarted: torch.Tensor
    ) -> None:
        """Redraw episode noise and pad all history slots for restarted rows.

        The full-width random draw and masked tensor writes are CUDA-graph safe;
        no reset-mask value is read by Python.
        """
        self._validate_sample(aux_state, joint_pos)
        assert self._aux is not None and self._joints is not None and self._noise is not None
        if restarted.shape != (aux_state.shape[0],) or restarted.dtype != torch.bool:
            raise ValueError("restarted must be a bool tensor with shape (B,)")
        if restarted.device != aux_state.device:
            raise ValueError("restarted and samples must be on the same device")
        aux_state, joint_pos = aux_state.detach(), joint_pos.detach()
        aux_mask = restarted[:, None, None]
        torch.where(aux_mask, aux_state[:, None], self._aux, out=self._aux)
        torch.where(aux_mask, joint_pos[:, None], self._joints, out=self._joints)
        fresh = torch.empty_like(self._noise).uniform_(-1.0, 1.0)
        torch.where(restarted[:, None], fresh, self._noise, out=self._noise)

    def _validate_sample(self, aux_state: torch.Tensor, joint_pos: torch.Tensor) -> None:
        if self._aux is None or self._joints is None or self._noise is None:
            raise RuntimeError("SensorHistory.begin must be called before advance or reset")
        if aux_state.shape != (self._aux.shape[0], 7):
            raise ValueError(f"expected aux_state shape {(self._aux.shape[0], 7)}")
        if joint_pos.shape != (self._joints.shape[0], self._joints.shape[2]):
            raise ValueError(
                f"expected joint_pos shape {(self._joints.shape[0], self._joints.shape[2])}"
            )
        if aux_state.device != self._aux.device or joint_pos.device != self._joints.device:
            raise ValueError("sensor samples must remain on the history device")

    @property
    def aux_history(self) -> torch.Tensor:
        if self._aux is None:
            raise RuntimeError("SensorHistory.begin must be called before reading history")
        return self._aux

    @property
    def joint_history(self) -> torch.Tensor:
        if self._joints is None:
            raise RuntimeError("SensorHistory.begin must be called before reading history")
        return self._joints

    @property
    def episode_noise(self) -> torch.Tensor:
        if self._noise is None:
            raise RuntimeError("SensorHistory.begin must be called before reading noise")
        return self._noise

    def read(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read an independently sampled lagged state and fixed episode noise."""
        if self._aux is None or self._joints is None or self._noise is None:
            raise RuntimeError("SensorHistory.begin must be called before read")
        batch = self._aux.shape[0]
        lag = torch.randint(self.lag[0], self.lag[1] + 1, (batch,), device=self._aux.device)
        index = self.lag[1] - lag
        rows = torch.arange(batch, device=self._aux.device)
        return (
            self._aux[rows, index].detach(),
            self._joints[rows, index].detach(),
            self._noise.detach().clone(),
        )


__all__ = ["SensorHistory"]
