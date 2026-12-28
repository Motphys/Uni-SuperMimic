"""The reference PHP depth-camera noise model."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

EPISODE_NOISE_DIM = 7
_EDGE = 1.0
_FAR_EDGE = 0.6
_BACKGROUND = 2.5
_BORDER = 3
_HOLE_RANGE = (0.2, 2.0)
_HOLE_LATTICE = (4, 5)


@dataclass(frozen=True)
class DepthNoiseConfig:
    """Noise magnitudes and probabilities used by the RayCamera sensor."""

    enabled: bool = False
    pixel_std: float = 0.03
    offset_std: float = 0.03
    edge_shuffle: float = 0.9
    edge_dropout: float = 0.7
    hole_share: float = 0.013
    mount_shift: float = 0.025
    mount_tilt: tuple[float, float, float] = (
        math.radians(2.5),
        math.radians(3.0),
        math.radians(2.5),
    )


class DepthNoise(nn.Module):
    """Transform metric depth images into noisy metric camera observations."""

    def __init__(self, cfg: DepthNoiseConfig, far: float, image_shape: tuple[int, int]) -> None:
        super().__init__()
        self.cfg = cfg
        self._far = far
        self._compiled_apply_noise: Callable[..., torch.Tensor] | None = None
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        self.register_buffer(
            "_sobel", torch.stack((sobel_x, sobel_x.T)).unsqueeze(1), persistent=False
        )
        self._hole_level = -math.inf
        if cfg.hole_share > 0.0:
            generator = torch.Generator().manual_seed(0)
            lattice = torch.randn(4096, 1, *_HOLE_LATTICE, generator=generator)
            field = F.interpolate(lattice, size=image_shape, mode="bicubic", align_corners=True)
            self._hole_level = FallbackQuantile(field.flatten()[::16], cfg.hole_share)

    def _apply(self, fn, recurse: bool = True):
        self._compiled_apply_noise = None
        return super()._apply(fn, recurse)

    def __getstate__(self):
        state = super().__getstate__()
        state["_compiled_apply_noise"] = None
        return state

    def _apply_noise(
        self,
        depth: torch.Tensor,
        offset: torch.Tensor,
        chance: torch.Tensor,
        row_jitter: torch.Tensor,
        col_jitter: torch.Tensor,
        lattice: torch.Tensor,
        pixel_noise: torch.Tensor,
    ) -> torch.Tensor:
        cfg, far = self.cfg, self._far
        _, height, width = depth.shape
        device = depth.device
        gradient = F.conv2d(depth.unsqueeze(1), self._sobel.to(device), padding=1).norm(dim=1)
        inner = torch.zeros(height, width, dtype=torch.bool, device=device)
        if height > 2 * _BORDER and width > 2 * _BORDER:
            inner[_BORDER:-_BORDER, _BORDER:-_BORDER] = True
        swaps = (gradient > _EDGE) & inner & (chance < cfg.edge_shuffle)
        swaps = F.max_pool2d(swaps.float().unsqueeze(1), 3, stride=1, padding=1) > 0.0
        rows = (torch.arange(height, device=device).view(1, height, 1) + row_jitter) % height
        cols = (torch.arange(width, device=device).view(1, 1, width) + col_jitter) % width
        neighbour = depth.flatten(1).gather(1, (rows * width + cols).flatten(1))
        depth = torch.where(swaps.squeeze(1), neighbour.view_as(depth), depth)
        reach = F.max_pool2d(depth.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
        at_background = (gradient > _FAR_EDGE) & inner & (reach > _BACKGROUND)
        lost = at_background & (chance < cfg.edge_dropout)
        field = F.interpolate(
            lattice, size=(height, width), mode="bicubic", align_corners=True
        ).squeeze(1)
        in_range = (depth > _HOLE_RANGE[0]) & (depth < _HOLE_RANGE[1])
        lost = lost | ((field < self._hole_level) & in_range)
        depth = torch.where(lost, far, depth)
        return depth + pixel_noise * cfg.pixel_std + offset[:, None, None] * cfg.offset_std

    def forward(self, depth: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        """Apply edge dropout, holes, pixel noise and episode offset to ``(B,H,W)`` metres."""
        if depth.ndim != 3 or offset.shape != (depth.shape[0],):
            raise ValueError(
                f"expected depth (B,H,W) and offset (B,), got {depth.shape}, {offset.shape}"
            )
        batch = depth.shape[0]
        device = depth.device
        chance = torch.rand_like(depth)
        row_jitter = torch.randint(-1, 2, depth.shape, device=device)
        col_jitter = torch.randint(-1, 2, depth.shape, device=device)
        lattice = torch.randn(batch, 1, *_HOLE_LATTICE, device=device)
        pixel_noise = torch.randn_like(depth)
        apply_noise = self._apply_noise
        if depth.is_cuda:
            if self._compiled_apply_noise is None:
                self._compiled_apply_noise = torch.compile(apply_noise)
            apply_noise = self._compiled_apply_noise
        return apply_noise(depth, offset, chance, row_jitter, col_jitter, lattice, pixel_noise)

    def forward_suffix(self, depth: torch.Tensor, offset: torch.Tensor, start: int) -> torch.Tensor:
        """Noise selected rows without drawing random values for motion rows."""
        if depth.ndim != 3 or not 0 <= start <= offset.shape[0]:
            raise ValueError("selected depth needs a valid full-batch suffix")
        batch = offset.shape[0]
        if depth.shape[0] != batch - start:
            raise ValueError("selected depth rows must equal full batch minus start")
        if start == batch:
            return depth
        return self.forward(depth, offset[start:])


def FallbackQuantile(value: torch.Tensor, share: float) -> float:
    """Compute a deterministic scalar without depending on a newer torch API."""
    return float(torch.quantile(value, share).item())


def image_offset(episode_noise: torch.Tensor) -> torch.Tensor:
    """Convert the episode's bounded image-offset sample to a standard normal."""
    if episode_noise.ndim != 2 or episode_noise.shape[-1] != EPISODE_NOISE_DIM:
        raise ValueError(f"episode_noise must have shape (B, 7), got {tuple(episode_noise.shape)}")
    return math.sqrt(2.0) * torch.erfinv(episode_noise[:, 6].clamp(-0.999999, 0.999999))


__all__ = ["DepthNoise", "DepthNoiseConfig", "EPISODE_NOISE_DIM", "image_offset"]
