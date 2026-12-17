"""Fixed-shape UniRay depth images for simulated and directly imagined body poses."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from unisim.backend.base import torch_device_matches
from unisim.perception.descriptors import GeomType, PoseTensorView
from unisim.perception.ray_query import (
    RayCollisionDescription,
    RayGeometryTensorView,
    RaySceneDescription,
    RayTraceFilter,
)
from unisim.utils.math import matrix_from_quat, quat_from_euler_xyz

from unisupermimic.contracts.geometry import matvec, quat_to_mat

EPISODE_NOISE_DIM = 7
BOX_DIM = 10
_EDGE = 1.0
_FAR_EDGE = 0.6
_BACKGROUND = 2.5
_BORDER = 3
_HOLE_RANGE = (0.2, 2.0)
_HOLE_LATTICE = (4, 5)


@dataclass(frozen=True)
class DepthNoiseCfg:
    """Sizes of the depth-camera effects, with the reference model's defaults."""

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
    """Apply edge, dropout, pixel, and episode-offset noise to metric z-depth."""

    _sobel: torch.Tensor

    def __init__(self, cfg: DepthNoiseCfg, far: float, image_shape: tuple[int, int]) -> None:
        super().__init__()
        self.cfg = cfg
        self._far = far
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        kernels = torch.stack([sobel_x, sobel_x.T]).unsqueeze(1)
        self.register_buffer("_sobel", kernels, persistent=False)
        self._hole_level = -math.inf
        if cfg.hole_share > 0.0:
            generator = torch.Generator().manual_seed(0)
            lattice = torch.randn(4096, 1, *_HOLE_LATTICE, generator=generator)
            field = F.interpolate(lattice, size=image_shape, mode="bicubic", align_corners=True)
            self._hole_level = torch.quantile(field.flatten()[::16], cfg.hole_share).item()

    def forward(self, depth: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        """Return noisy ``(B,H,W)`` depth; missing pixels report ``far``."""
        cfg, far = self.cfg, self._far
        batch, height, width = depth.shape
        device = depth.device
        gradient = F.conv2d(depth.unsqueeze(1), self._sobel, padding=1).norm(dim=1)
        inner = torch.zeros(height, width, dtype=torch.bool, device=device)
        inner[_BORDER:-_BORDER, _BORDER:-_BORDER] = True
        chance = torch.rand_like(depth)

        swaps = (gradient > _EDGE) & inner & (chance < cfg.edge_shuffle)
        swaps = F.max_pool2d(swaps.float().unsqueeze(1), 3, stride=1, padding=1) > 0.0
        rows = torch.arange(height, device=device).view(1, height, 1)
        cols = torch.arange(width, device=device).view(1, 1, width)
        rows = (rows + torch.randint(-1, 2, depth.shape, device=device)) % height
        cols = (cols + torch.randint(-1, 2, depth.shape, device=device)) % width
        neighbour = depth.flatten(1).gather(1, (rows * width + cols).flatten(1))
        depth = torch.where(swaps.squeeze(1), neighbour.view_as(depth), depth)

        reach = F.max_pool2d(depth.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
        at_background = (gradient > _FAR_EDGE) & inner & (reach > _BACKGROUND)
        lost = at_background & (chance < cfg.edge_dropout)
        lattice = torch.randn(batch, 1, *_HOLE_LATTICE, device=device)
        field = F.interpolate(
            lattice, size=(height, width), mode="bicubic", align_corners=True
        ).squeeze(1)
        in_range = (depth > _HOLE_RANGE[0]) & (depth < _HOLE_RANGE[1])
        lost = lost | ((field < self._hole_level) & in_range)
        depth = torch.where(lost, far, depth)
        depth = depth + torch.randn_like(depth) * cfg.pixel_std
        return depth + (offset * cfg.offset_std).view(batch, 1, 1)


def image_offset(episode_noise: torch.Tensor) -> torch.Tensor:
    """Convert the seventh episode-noise entry from uniform to standard normal."""
    return math.sqrt(2.0) * torch.erfinv(episode_noise[:, 6].clamp(-0.999999, 0.999999))


@dataclass(frozen=True)
class DepthCameraCfg:
    """D435i-like camera mounted on a robot body; depth is normalized to [-0.5, 0.5]."""

    body: str = "torso_link"
    world_body: str = "world"
    pos: tuple[float, float, float] = (0.01, 0.01, 0.44)
    pitch: float = math.radians(27.0)
    height: int = 58
    width: int = 87
    focal: tuple[float, float] = (47.464, 53.465)
    center: tuple[float, float] = (43.5, 28.0)
    near: float = 0.3
    far: float = 3.0
    sees_robot: bool = False
    noise: DepthNoiseCfg = field(default_factory=DepthNoiseCfg)

    def __post_init__(self) -> None:
        """Validate fixed camera geometry before caster construction."""
        if self.height <= 0 or self.width <= 0:
            raise ValueError("depth image dimensions must be positive")
        if any(value <= 0.0 or not math.isfinite(value) for value in self.focal):
            raise ValueError("depth focal lengths must be positive and finite")
        if any(not math.isfinite(value) for value in (*self.center, *self.pos, self.pitch)):
            raise ValueError("depth camera mount and principal point must be finite")
        if not 0.0 <= self.near < self.far or not math.isfinite(self.far):
            raise ValueError("depth range must satisfy 0 <= near < far")
        if not self.body or not self.world_body:
            raise ValueError("depth camera body names must be non-empty")


@dataclass(frozen=True)
class BodyCapsules:
    """Per-environment body-local capsule endpoints and radii."""

    body_names: tuple[str, ...]
    start: torch.Tensor
    end: torch.Tensor
    radius: torch.Tensor


class DepthSensorFeed:
    """Keep pose history and episode noise for the reference camera's inclusive lag range."""

    def __init__(self, body_names: Sequence[str], lag: tuple[int, int] = (0, 0)) -> None:
        if not 0 <= lag[0] <= lag[1]:
            raise ValueError(f"a lag range runs from a low to a high step count: {lag}")
        self.body_names = tuple(body_names)
        self._lag = lag
        self._pos: torch.Tensor | None = None
        self._quat: torch.Tensor | None = None
        self._noise: torch.Tensor | None = None

    @property
    def max_lag(self) -> int:
        """Largest control-step lag retained by the feed."""
        return self._lag[1]

    def clear(self) -> None:
        """Forget all pose and episode-noise history."""
        self._pos = self._quat = self._noise = None

    def begin(self, body_pos: torch.Tensor, body_quat: torch.Tensor) -> None:
        """Begin episodes from ``(B,T,N,3)/(B,T,N,4)`` pose history, oldest first."""
        keep = self.max_lag + 1
        if body_pos.shape[1] < keep or body_quat.shape != (*body_pos.shape[:-1], 4):
            raise ValueError("lagged pose history has incompatible shapes")
        self._pos = body_pos[:, -keep:].detach()
        self._quat = body_quat[:, -keep:].detach()
        self._noise = (
            torch.rand(body_pos.shape[0], EPISODE_NOISE_DIM, device=body_pos.device) * 2 - 1
        )

    def advance(
        self,
        body_pos: torch.Tensor,
        body_quat: torch.Tensor,
        restarted: torch.Tensor | None = None,
    ) -> None:
        """Append one ``(B,N,3)/(B,N,4)`` pose and optionally restart episode rows."""
        body_pos, body_quat = body_pos.detach(), body_quat.detach()
        if self._pos is None or self._quat is None or self._noise is None:
            repeat = self.max_lag + 1
            self.begin(
                body_pos.unsqueeze(1).repeat(1, repeat, 1, 1),
                body_quat.unsqueeze(1).repeat(1, repeat, 1, 1),
            )
            return
        pos = torch.cat([self._pos[:, 1:], body_pos.unsqueeze(1)], dim=1)
        quat = torch.cat([self._quat[:, 1:], body_quat.unsqueeze(1)], dim=1)
        if restarted is not None:
            fresh = restarted.bool()
            pos = torch.where(fresh.view(-1, 1, 1, 1), body_pos.unsqueeze(1), pos)
            quat = torch.where(fresh.view(-1, 1, 1, 1), body_quat.unsqueeze(1), quat)
            redrawn = torch.rand_like(self._noise) * 2 - 1
            self._noise = torch.where(fresh.view(-1, 1), redrawn, self._noise)
        self._pos, self._quat = pos, quat

    def read(self) -> tuple[PoseTensorView, torch.Tensor]:
        """Return one independently sampled lag per row and its persistent episode noise."""
        if self._pos is None or self._quat is None or self._noise is None:
            raise RuntimeError("the depth feed has taken in no pose yet")
        low, high = self._lag
        rows = torch.arange(self._pos.shape[0], device=self._pos.device)
        lag = torch.randint(low, high + 1, rows.shape, device=rows.device)
        pose = PoseTensorView(
            self.body_names,
            self._pos[rows, high - lag].contiguous(),
            self._quat[rows, high - lag].contiguous(),
        )
        return pose, self._noise


class DepthCamera(nn.Module):
    """Trace box terrain and optional body capsules through UniRay's tensor hot path."""

    _rays: torch.Tensor
    _ray_cos: torch.Tensor
    _mount_pos: torch.Tensor
    _mount_tilt: torch.Tensor
    _ray_origins: torch.Tensor
    _ray_directions: torch.Tensor
    _geom_sizes: torch.Tensor
    _geom_local_pos: torch.Tensor
    _geom_local_quat: torch.Tensor
    _geom_enabled: torch.Tensor
    _geom_mesh_ids: torch.Tensor

    def __init__(
        self,
        boxes: torch.Tensor,
        body_names: Sequence[str],
        cfg: DepthCameraCfg | None = None,
        *,
        capsules: BodyCapsules | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg = cfg or DepthCameraCfg()
        if boxes.ndim != 3 or boxes.shape[-1] != BOX_DIM:
            raise ValueError("boxes must have shape (num_envs, num_boxes, 10)")
        if boxes.shape[0] <= 0 or boxes.shape[1] <= 0 or boxes.dtype != torch.float32:
            raise ValueError("boxes must be a non-empty float32 tensor")
        self.body_names = tuple(body_names)
        if len(set(self.body_names)) != len(self.body_names):
            raise ValueError("depth body names must be unique")
        for name in (cfg.world_body, cfg.body):
            if name not in self.body_names:
                raise KeyError(f"depth body {name!r} is absent from {self.body_names}")
        if cfg.sees_robot != (capsules is not None):
            raise ValueError("sees_robot and capsules must be enabled together")
        self.num_envs, self.num_boxes = boxes.shape[:2]
        self.num_pixels = cfg.height * cfg.width
        self.device = boxes.device
        self._camera_index = self.body_names.index(cfg.body)
        self._world_index = self.body_names.index(cfg.world_body)
        self._num_capsules = 0 if capsules is None else len(capsules.body_names)
        self.collision = self._describe(boxes, capsules)
        self._ray_filter = RayTraceFilter(excluded_body_ids=(self._camera_index,))
        self._ray_filter.geom_mask(self.collision)

        v, u = torch.meshgrid(
            torch.arange(cfg.height, device=self.device) + 0.5,
            torch.arange(cfg.width, device=self.device) + 0.5,
            indexing="ij",
        )
        (fx, fy), (cx, cy) = cfg.focal, cfg.center
        rays = torch.stack([torch.ones_like(u), -(u - cx) / fx, -(v - cy) / fy], dim=-1)
        rays = rays.reshape(-1, 3)
        ray_cos = 1.0 / rays.norm(dim=-1)
        rays = rays * ray_cos[:, None]
        c, s = math.cos(cfg.pitch), math.sin(cfg.pitch)
        mount = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=self.device)
        self.register_buffer("_rays", (rays @ mount.T).contiguous(), persistent=False)
        self.register_buffer("_ray_cos", ray_cos, persistent=False)
        self._max_distance = cfg.far / float(ray_cos.min().item())
        self.register_buffer(
            "_mount_pos", torch.tensor(cfg.pos, device=self.device), persistent=False
        )
        self.register_buffer(
            "_mount_tilt", torch.tensor(cfg.noise.mount_tilt, device=self.device), persistent=False
        )
        self.register_buffer(
            "_ray_origins",
            torch.empty(self.num_envs, self.num_pixels, 3, device=self.device),
            persistent=False,
        )
        self.register_buffer(
            "_ray_directions", torch.empty_like(self._ray_origins), persistent=False
        )
        self._noise = None
        if cfg.noise.enabled:
            self._noise = DepthNoise(cfg.noise, cfg.far, (cfg.height, cfg.width)).to(self.device)
        self._caster: Any = None
        self._closed = False
        self._build_caster()
        self._build_geometry_buffers(boxes, capsules)

    def _describe(
        self, boxes: torch.Tensor, capsules: BodyCapsules | None
    ) -> RayCollisionDescription:
        """Build the immutable topology once; runtime values remain Torch-resident."""
        initial = boxes[0].detach().cpu().numpy().astype(np.float64)
        types = [GeomType.PLANE] + [GeomType.BOX] * self.num_boxes
        sizes = [np.zeros(3)] + list(0.5 * initial[:, 7:10])
        positions = [np.zeros(3)] + list(initial[:, 0:3])
        quats = [np.array([1.0, 0.0, 0.0, 0.0])] + list(initial[:, 3:7])
        owners = [self._world_index] * (1 + self.num_boxes)
        names = ["ground"] + [f"box_{index}" for index in range(self.num_boxes)]
        if capsules is not None:
            start, end, radius = self._validate_capsules(capsules)
            center, quat, half_length = _capsule_pose(
                start[0].detach().cpu().numpy(), end[0].detach().cpu().numpy()
            )
            for index, body in enumerate(capsules.body_names):
                if body not in self.body_names:
                    raise KeyError(f"capsule body {body!r} is absent from {self.body_names}")
                types.append(GeomType.CAPSULE)
                sizes.append(np.array([radius[0, index].item(), half_length[index], 0.0]))
                positions.append(center[index])
                quats.append(quat[index])
                owners.append(self.body_names.index(body))
                names.append(f"capsule_{index}:{body}")
        scene = RaySceneDescription(
            num_bodies=len(self.body_names),
            geom_types=tuple(types),
            geom_sizes=np.asarray(sizes),
            geom_local_pos=np.asarray(positions),
            geom_local_quat=np.asarray(quats),
            geom_body_ids=np.asarray(owners, dtype=np.intp),
            body_names=self.body_names,
        )
        return RayCollisionDescription(scene=scene, geom_names=tuple(names))

    def _validate_capsules(self, capsules: BodyCapsules) -> tuple[torch.Tensor, ...]:
        count = len(capsules.body_names)
        expected = (self.num_envs, count, 3)
        if (
            count == 0
            or capsules.start.shape != expected
            or capsules.end.shape != expected
            or capsules.radius.shape != (self.num_envs, count)
            or capsules.start.device != self.device
            or capsules.end.device != self.device
            or capsules.radius.device != self.device
            or any(
                t.dtype != torch.float32 for t in (capsules.start, capsules.end, capsules.radius)
            )
        ):
            raise ValueError("capsules must be per-environment float32 tensors on the box device")
        return capsules.start, capsules.end, capsules.radius

    def _build_caster(self) -> None:
        caster = _create_ray_caster(
            num_envs=self.num_envs,
            num_rays=self.num_pixels,
            device=self.device,
            collision=self.collision,
        )
        try:
            capabilities = caster.get_ray_capabilities()
            if not (
                capabilities.supports_tensor_pose_sync
                and capabilities.supports_tensor_geometry_sync
                and capabilities.supports_tensor_rays
                and capabilities.supports_device_output
                and capabilities.supports_static_filter
                and capabilities.stream_event_ownership == "caller"
                and torch_device_matches(capabilities.torch_devices, self.device)
            ):
                raise NotImplementedError("UniRay lacks the required tensor depth profile")
            caster.materialize(self.collision.scene)
            caster.bind_pose_layout(self.body_names)
        except Exception:
            caster.close()
            raise
        self._caster = caster

    def _build_geometry_buffers(self, boxes: torch.Tensor, capsules: BodyCapsules | None) -> None:
        count = self.collision.num_geoms
        self.register_buffer(
            "_geom_sizes",
            torch.zeros(self.num_envs, count, 3, device=self.device),
            persistent=False,
        )
        self.register_buffer(
            "_geom_local_pos", torch.zeros_like(self._geom_sizes), persistent=False
        )
        self.register_buffer(
            "_geom_local_quat",
            torch.zeros(self.num_envs, count, 4, device=self.device),
            persistent=False,
        )
        self._geom_local_quat[..., 0] = 1.0
        self.register_buffer(
            "_geom_enabled",
            torch.ones(self.num_envs, count, dtype=torch.bool, device=self.device),
            persistent=False,
        )
        self.register_buffer(
            "_geom_mesh_ids",
            torch.full((self.num_envs, count), -1, dtype=torch.int32, device=self.device),
            persistent=False,
        )
        if capsules is not None:
            start, end, radius = self._validate_capsules(capsules)
            center, quat, half_length = _capsule_pose_tensor(start, end)
            first = 1 + self.num_boxes
            self._geom_sizes[:, first:, 0].copy_(radius)
            self._geom_sizes[:, first:, 1].copy_(half_length)
            self._geom_local_pos[:, first:].copy_(center)
            self._geom_local_quat[:, first:].copy_(quat)
            self._geom_enabled[:, first:] = radius > 0.0
        self._geometry = RayGeometryTensorView(
            self._geom_sizes,
            self._geom_local_pos,
            self._geom_local_quat,
            self._geom_enabled,
            self._geom_mesh_ids,
        )
        self._write_geometry(boxes)

    def _write_geometry(self, boxes: torch.Tensor) -> None:
        if boxes.shape != (self.num_envs, self.num_boxes, BOX_DIM):
            raise ValueError("depth boxes changed their fixed shape")
        if boxes.device != self.device or boxes.dtype != torch.float32:
            raise ValueError("depth boxes must remain float32 on the bound device")
        box_slice = slice(1, 1 + self.num_boxes)
        self._geom_sizes[:, box_slice].copy_(0.5 * boxes[..., 7:10])
        self._geom_local_pos[:, box_slice].copy_(boxes[..., 0:3])
        self._geom_local_quat[:, box_slice].copy_(boxes[..., 3:7])
        self._geom_enabled[:, box_slice] = (boxes[..., 7:10] > 0.0).all(dim=-1)
        self._caster.update_geometry_tensor(self._geometry, refit=False)

    @torch.no_grad()
    def forward(
        self,
        body_pos: torch.Tensor,
        body_quat: torch.Tensor,
        boxes: torch.Tensor,
        episode_noise: torch.Tensor | None = None,
        update_geometry: bool = True,
    ) -> torch.Tensor:
        """Image directly imagined ``(B,N,3)/(B,N,4)`` wxyz body poses without gradients."""
        return self.trace(
            PoseTensorView(self.body_names, body_pos, body_quat),
            boxes,
            episode_noise,
            update_geometry=update_geometry,
        )

    @torch.no_grad()
    def trace(
        self,
        pose: PoseTensorView,
        boxes: torch.Tensor,
        episode_noise: torch.Tensor | None = None,
        update_geometry: bool = True,
    ) -> torch.Tensor:
        """Trace a public pose view and return flattened normalized optical-z depth."""
        if self._closed or self._caster is None:
            raise RuntimeError("depth camera is closed")
        if pose.body_names != self.body_names:
            raise ValueError("depth pose body order differs from the bound descriptor")
        if self._noise is not None:
            if episode_noise is None or episode_noise.shape != (self.num_envs, EPISODE_NOISE_DIM):
                raise ValueError("a noisy depth camera needs (B,7) episode noise")
        rotation = quat_to_mat(pose.quat_w[:, self._camera_index])
        mount_pos = self._mount_pos
        rays = self._rays
        if self._noise is not None and episode_noise is not None:
            mount_pos = mount_pos + episode_noise[:, 0:3] * self.cfg.noise.mount_shift
            tilt = (episode_noise[:, 3:6] * self._mount_tilt).unbind(-1)
            tilt_mat = matrix_from_quat(quat_from_euler_xyz(*tilt))
            rays = torch.einsum("rj,bkj->brk", rays, tilt_mat)
        origin = pose.pos_w[:, self._camera_index] + matvec(rotation, mount_pos)
        self._ray_origins.copy_(origin.unsqueeze(1))
        self._ray_directions.copy_(matvec(rotation.unsqueeze(1), rays))
        if update_geometry:
            self._write_geometry(boxes)
        self._caster.update_pose_tensor(pose)
        result = self._caster.trace_tensor(
            self._ray_origins,
            self._ray_directions,
            self._max_distance,
            min_distance=0.0,
            ray_filter=self._ray_filter,
        )
        depth = torch.where(result.hit, result.distance * self._ray_cos, self.cfg.far)
        depth = depth.clamp(self.cfg.near, self.cfg.far)
        if self._noise is not None and episode_noise is not None:
            image = depth.view(-1, self.cfg.height, self.cfg.width)
            depth = self._noise(image, image_offset(episode_noise)).flatten(1)
            return (depth - self.cfg.near) / (self.cfg.far - self.cfg.near) - 0.5
        return ((depth - self.cfg.near) / (self.cfg.far - self.cfg.near) - 0.5).flatten(1)

    def close(self) -> None:
        """Release the caster; repeated closes are harmless."""
        self._closed = True
        caster, self._caster = self._caster, None
        if caster is not None:
            caster.close()


def _capsule_pose(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = 0.5 * (start + end)
    axis = end - start
    length = np.linalg.norm(axis, axis=-1)
    direction = axis / np.maximum(length[:, None], 1.0e-12)
    quat = np.zeros((*start.shape[:-1], 4), dtype=np.float64)
    quat[..., 0] = 1.0 + direction[..., 2]
    quat[..., 1] = -direction[..., 1]
    quat[..., 2] = direction[..., 0]
    opposite = direction[..., 2] < -0.999999
    quat[opposite] = np.array([0.0, 1.0, 0.0, 0.0])
    degenerate = length < 1.0e-12
    quat[degenerate] = np.array([1.0, 0.0, 0.0, 0.0])
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    quat = quat / np.maximum(norm, 1.0e-12)
    return center, quat, 0.5 * length


def _capsule_pose_tensor(
    start: torch.Tensor, end: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    center = 0.5 * (start + end)
    axis = end - start
    length = torch.linalg.vector_norm(axis, dim=-1)
    direction = axis / length.clamp(min=1.0e-12).unsqueeze(-1)
    quat = torch.zeros((*start.shape[:-1], 4), dtype=start.dtype, device=start.device)
    quat[..., 0] = 1.0 + direction[..., 2]
    quat[..., 1] = -direction[..., 1]
    quat[..., 2] = direction[..., 0]
    opposite = direction[..., 2] < -0.999999
    fallback = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=start.dtype, device=start.device)
    quat = torch.where(opposite.unsqueeze(-1), fallback, quat)
    identity = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=start.dtype, device=start.device)
    quat = torch.where((length < 1.0e-12).unsqueeze(-1), identity, quat)
    quat = F.normalize(quat, dim=-1)
    return center, quat, 0.5 * length


def _create_ray_caster(**options: Any) -> Any:
    """Construct UniRay only through UniSim's public plugin factory."""
    import unisim

    return unisim.create_ray_caster("uniray", **options)


__all__ = [
    "BOX_DIM",
    "BodyCapsules",
    "DepthCamera",
    "DepthCameraCfg",
    "DepthNoise",
    "DepthNoiseCfg",
    "DepthSensorFeed",
    "EPISODE_NOISE_DIM",
    "image_offset",
]
