"""RayCamera depth conversion and the visual sensor noise contract."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn

from unisupermimic.contracts.geometry import matvec, quat_to_mat

from .depth_noise import DepthNoise, DepthNoiseConfig, image_offset


@dataclass(frozen=True)
class RayCameraDepthConfig:
    """Fixed optical-depth and normalization parameters for the policy sensor."""

    height: int = 58
    width: int = 87
    near: float = 0.3
    far: float = 3.0
    noise: DepthNoiseConfig = DepthNoiseConfig()

    def __post_init__(self) -> None:
        if self.height <= 0 or self.width <= 0:
            raise ValueError("RayCamera image dimensions must be positive")
        if not 0.0 <= self.near < self.far:
            raise ValueError("RayCamera requires 0 <= near < far")


def max_ray_distance(
    height: int,
    width: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    far: float,
) -> float:
    """Cover ``far`` optical-axis metres along the most oblique pixel ray."""
    if height <= 0 or width <= 0 or min(fx, fy, far) <= 0.0:
        raise ValueError("camera size, focal lengths and far plane must be positive")
    max_du = max(abs(0.5 - cx), abs(width - 0.5 - cx))
    max_dv = max(abs(0.5 - cy), abs(height - 0.5 - cy))
    return far * math.sqrt(1.0 + (max_du / fx) ** 2 + (max_dv / fy) ** 2)


def apply_mount_noise(
    ray_origins: torch.Tensor,
    local_directions: torch.Tensor,
    body_rotation: torch.Tensor,
    episode_noise: torch.Tensor,
    config: DepthNoiseConfig,
    mount_tilt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the reference episode-fixed camera translation and XYZ tilt.

    ``ray_origins`` are the already transformed nominal world origins from
    ``RayScan``.  The returned rays remain unit length and use the same body
    frame as the configured camera pattern, so the caller can pass them back to
    the RayCamera caster without an analytic-depth fallback.
    """
    if ray_origins.ndim != 3 or ray_origins.shape[-1] != 3:
        raise ValueError("ray_origins must have shape (B, pixels, 3)")
    if local_directions.ndim != 2 or local_directions.shape[-1] != 3:
        raise ValueError("local_directions must have shape (pixels, 3)")
    if body_rotation.shape != (ray_origins.shape[0], 3, 3):
        raise ValueError("body_rotation must have shape (B, 3, 3)")
    if episode_noise.shape != (ray_origins.shape[0], 7):
        raise ValueError("episode_noise must have shape (B, 7)")
    if config.mount_shift == 0.0 and not any(config.mount_tilt):
        return ray_origins, torch.einsum("bij,rj->bri", body_rotation, local_directions)

    shift = episode_noise[:, :3] * config.mount_shift
    origins = ray_origins + matvec(body_rotation, shift).unsqueeze(1)
    if mount_tilt is None:
        mount_tilt = ray_origins.new_tensor(config.mount_tilt)
    tilt = episode_noise[:, 3:6] * mount_tilt
    half = tilt * 0.5
    cx, cy, cz = half.cos().unbind(-1)
    sx, sy, sz = half.sin().unbind(-1)
    quat = torch.stack(
        (
            cx * cy * cz + sx * sy * sz,
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
        ),
        -1,
    )
    local_rotation = quat_to_mat(quat)
    world_rotation = torch.matmul(body_rotation, local_rotation)
    directions = torch.einsum("bij,rj->bri", world_rotation, local_directions)
    return origins, directions


class RayCameraDepth(nn.Module):
    """Convert raw UniLab RayScan distances into normalized optical-axis depth.

    RayScan returns distances along unit rays.  The policy contract is optical
    axis ``z`` distance, so each raw distance is multiplied by the ray's cosine
    with the camera forward axis before clamping, noise, and normalization.
    """

    def __init__(
        self,
        ray_directions: torch.Tensor,
        optical_axis: torch.Tensor,
        config: RayCameraDepthConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or RayCameraDepthConfig()
        if ray_directions.ndim != 2 or ray_directions.shape[-1] != 3:
            raise ValueError("ray_directions must have shape (pixels, 3)")
        if optical_axis.shape != (3,):
            raise ValueError("optical_axis must have shape (3,)")
        if ray_directions.shape[0] != self.config.height * self.config.width:
            raise ValueError("ray_directions do not match the configured image shape")
        axis = optical_axis.to(device=ray_directions.device, dtype=ray_directions.dtype)
        axis = axis / torch.linalg.vector_norm(axis)
        directions = ray_directions / torch.linalg.vector_norm(ray_directions, dim=-1, keepdim=True)
        ray_cos = directions @ axis
        if bool((ray_cos <= 0.0).any()):
            raise ValueError("all RayCamera rays must point into the optical hemisphere")
        self.num_pixels = self.config.height * self.config.width
        self.register_buffer("ray_cos", ray_cos, persistent=False)
        self.register_buffer(
            "mount_tilt",
            torch.tensor(
                self.config.noise.mount_tilt,
                dtype=ray_directions.dtype,
                device=ray_directions.device,
            ),
            persistent=False,
        )
        self.noise = (
            DepthNoise(self.config.noise, self.config.far, (self.config.height, self.config.width))
            if self.config.noise.enabled
            else None
        )

    def optical_axis_distance(self, raw_distance: torch.Tensor) -> torch.Tensor:
        """Convert raw unit-ray distance to clamped optical-axis distance in metres."""
        if raw_distance.ndim != 2 or raw_distance.shape[-1] != self.num_pixels:
            raise ValueError(
                f"raw RayScan distance must have shape (B, {self.num_pixels}), "
                f"got {tuple(raw_distance.shape)}"
            )
        return (raw_distance * self.ray_cos.to(raw_distance)).clamp(
            self.config.near, self.config.far
        )

    def process(
        self, raw_distance: torch.Tensor, episode_noise: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return normalized ``(B, H*W)`` depth from a real RayScan sample."""
        depth = self.optical_axis_distance(raw_distance)
        if self.noise is not None:
            if episode_noise is None:
                raise ValueError("RayCamera noise requires episode_noise")
            depth = self.noise(
                depth.view(-1, self.config.height, self.config.width), image_offset(episode_noise)
            ).flatten(1)
        return (depth - self.config.near) / (self.config.far - self.config.near) - 0.5

    def process_suffix(
        self,
        raw_distance: torch.Tensor,
        episode_noise: torch.Tensor | None,
        *,
        start: int,
    ) -> torch.Tensor:
        """Process only selected vision rows from a full-batch noise record."""
        if raw_distance.ndim != 2 or not 0 <= start:
            raise ValueError("selected RayCamera depth needs a valid batch suffix")
        if episode_noise is not None and episode_noise.shape[0] < start + raw_distance.shape[0]:
            raise ValueError("episode_noise does not cover the selected depth suffix")
        selected_noise = None if episode_noise is None else episode_noise[start:]
        return self.process(raw_distance, selected_noise)

    def forward(
        self, raw_distance: torch.Tensor, episode_noise: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.process(raw_distance, episode_noise)


__all__ = ["RayCameraDepth", "RayCameraDepthConfig", "apply_mount_noise", "max_ray_distance"]
