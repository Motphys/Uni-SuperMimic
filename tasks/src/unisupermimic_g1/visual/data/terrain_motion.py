"""Validated PHP/Parkour terrain-motion tables and per-env command state."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..terrain.boxes import BOX_DIM, padding_boxes

BOX_POOL_SIZE = 16
DIRECTION_DIM = 15


def displace_boxes(
    table: torch.Tensor,
    root_pos: torch.Tensor,
    clip_ends: torch.Tensor,
    shift: float = 0.0,
    height_scale: float = 1.0,
) -> torch.Tensor:
    """Move clip-local boxes along the reference path and scale their heights."""
    if table.ndim != 4 or table.shape[-2:] != (BOX_POOL_SIZE, BOX_DIM):
        raise ValueError("table must have shape (clips, variants, 16, 10)")
    result = table.clone()
    result[..., 2] *= height_scale
    result[..., 9] *= height_scale
    if shift == 0.0:
        return result
    starts = torch.cat(
        (torch.zeros(1, dtype=torch.long, device=clip_ends.device), clip_ends[:-1] + 1)
    )
    for clip, (start, end) in enumerate(zip(starts.tolist(), clip_ends.tolist(), strict=True)):
        if end <= start:
            continue
        direction = root_pos[end, :2] - root_pos[start, :2]
        length = direction.norm()
        tangent = direction / length.clamp(min=1.0e-8)
        result[clip, ..., 0] += shift * tangent[0]
        result[clip, ..., 1] += shift * tangent[1]
    return result


@dataclass(frozen=True)
class TerrainMotionDataset:
    """All fixed data needed to bind motion clips to terrain variants."""

    root_state: torch.Tensor
    terrain_boxes: torch.Tensor
    clip_starts: torch.Tensor
    clip_lengths: torch.Tensor
    directions: torch.Tensor
    names: tuple[str, ...] = ()
    train_variants: tuple[int, ...] = tuple(range(8))
    test_variants: tuple[int, ...] = (8, 9)

    def __post_init__(self) -> None:
        if self.root_state.ndim != 2 or self.root_state.shape[-1] != 71:
            raise ValueError("root_state must have shape (frames, 71)")
        if self.terrain_boxes.ndim != 4 or self.terrain_boxes.shape[-2:] != (
            BOX_POOL_SIZE,
            BOX_DIM,
        ):
            raise ValueError("terrain_boxes must have shape (clips, variants, 16, 10)")
        if self.clip_starts.ndim != 1 or self.clip_lengths.shape != self.clip_starts.shape:
            raise ValueError("clip starts and lengths must be one-dimensional and aligned")
        if self.clip_starts.numel() != self.terrain_boxes.shape[0]:
            raise ValueError("one terrain table row is required per clip")
        if self.names and len(self.names) != self.clip_starts.numel():
            raise ValueError("names must contain one entry per clip")
        if self.directions.shape != (self.root_state.shape[0], DIRECTION_DIM):
            raise ValueError("directions must have shape (frames, 15)")
        if self.clip_lengths.min().item() < 2:
            raise ValueError("every clip must contain at least two frames")
        if self.clip_starts[0].item() != 0 or not torch.equal(
            self.clip_starts[1:], self.clip_starts[:-1] + self.clip_lengths[:-1]
        ):
            raise ValueError("clip starts must form a contiguous frame partition")

    @classmethod
    def from_npz(
        cls,
        path: str,
        *,
        train_variants: tuple[int, ...] = tuple(range(8)),
        test_variants: tuple[int, ...] = (8, 9),
    ) -> "TerrainMotionDataset":
        """Load a trusted preprocessed dataset and validate every required field."""
        import numpy as np

        with np.load(path, allow_pickle=False) as data:
            required = {"root_state", "terrain_boxes", "clip_starts", "clip_lengths", "directions"}
            missing = sorted(required - set(data.files))
            if missing:
                raise ValueError(f"dataset is missing fields: {missing}")
            tensors = {name: torch.from_numpy(data[name]) for name in required}
        return cls(**tensors, train_variants=train_variants, test_variants=test_variants)

    @classmethod
    def from_clip_directory(
        cls,
        path: str,
        *,
        expected_clips: int | None = None,
        train_variants: tuple[int, ...] = tuple(range(8)),
        test_variants: tuple[int, ...] = (8, 9),
    ) -> "TerrainMotionDataset":
        """Pack converted official clip NPZs into device-ready fixed-size tables."""
        from pathlib import Path

        import numpy as np

        files = sorted(Path(path).expanduser().glob("*.npz"))
        if not files:
            raise ValueError(f"no converted clips found in {path}")
        if expected_clips is not None and len(files) != expected_clips:
            raise ValueError(f"expected {expected_clips} clips, found {len(files)}")
        roots, terrain, directions, lengths = [], [], [], []
        variant_count: int | None = None
        for file in files:
            with np.load(file, allow_pickle=False) as clip:
                fps = float(np.asarray(clip["fps"]).reshape(()))
                if not np.isclose(fps, 50.0):
                    raise ValueError(f"{file}: expected 50 Hz, got {fps}")
                positions = clip["root_pos_w"].astype(np.float32)
                quaternions = clip["root_quat_w"].astype(np.float32)
                joint_pos = clip["joint_pos"].astype(np.float32)
                joint_vel = clip["joint_vel"].astype(np.float32)
                root_lin = clip["root_lin_vel_w"].astype(np.float32)
                root_ang = clip["root_ang_vel_w"].astype(np.float32)
                if (
                    joint_pos.ndim != 2
                    or joint_pos.shape[1] != 29
                    or joint_vel.shape != joint_pos.shape
                ):
                    raise ValueError(f"{file}: invalid joint arrays")
                frames = joint_pos.shape[0]
                if (
                    min(
                        positions.shape[0],
                        quaternions.shape[0],
                        root_lin.shape[0],
                        root_ang.shape[0],
                    )
                    != frames
                ):
                    raise ValueError(f"{file}: motion fields have inconsistent frame counts")
                boxes = clip["terrain_boxes"].astype(np.float32)
                if boxes.ndim != 3 or boxes.shape[-1] != BOX_DIM or boxes.shape[1] < 1:
                    raise ValueError(f"{file}: invalid terrain_boxes shape {boxes.shape}")
                if variant_count is None:
                    variant_count = int(boxes.shape[1])
                elif variant_count != boxes.shape[1]:
                    raise ValueError(f"{file}: terrain variant count differs")
                if boxes.shape[0] > BOX_POOL_SIZE:
                    raise ValueError(
                        f"{file}: {boxes.shape[0]} boxes exceed pool size {BOX_POOL_SIZE}"
                    )
                padded = np.zeros((variant_count, BOX_POOL_SIZE, BOX_DIM), dtype=np.float32)
                padded[..., 2] = -1000.0
                padded[..., 3] = 1.0
                padded[..., 7:10] = 0.1
                padded[:, : boxes.shape[0]] = boxes.transpose(1, 0, 2)
                ref = np.concatenate(
                    (positions, quaternions, joint_pos, root_lin, root_ang, joint_vel), axis=-1
                )
                roots.append(torch.from_numpy(ref))
                terrain.append(torch.from_numpy(padded))
                directions.append(
                    torch.from_numpy(clip["vel_cmd"].astype(np.float32))
                    if "vel_cmd" in clip.files
                    else torch.zeros(frames, DIRECTION_DIM)
                )
                lengths.append(frames)
        assert variant_count is not None
        lengths_tensor = torch.tensor(lengths, dtype=torch.long)
        starts = torch.cumsum(
            torch.cat((torch.zeros(1, dtype=torch.long), lengths_tensor[:-1])), dim=0
        )
        return cls(
            torch.cat(roots),
            torch.stack(terrain),
            starts,
            lengths_tensor,
            torch.cat(directions),
            names=tuple(file.stem for file in files),
            train_variants=train_variants,
            test_variants=test_variants,
        )

    @property
    def clip_count(self) -> int:
        return int(self.clip_starts.numel())

    @property
    def frame_count(self) -> int:
        return int(self.root_state.shape[0])

    def clip_ids(self, frames: torch.Tensor) -> torch.Tensor:
        ends = self.clip_starts + self.clip_lengths
        return torch.bucketize(frames, ends, right=True)

    def terrain(self, clip_ids: torch.Tensor, variants: torch.Tensor) -> torch.Tensor:
        if variants.ndim != 1 or clip_ids.shape != variants.shape:
            raise ValueError("clip_ids and variants must have the same shape")
        return self.terrain_boxes[clip_ids, variants]


class TerrainMotionCommand:
    """Per-environment clip frame and terrain-variant state with masked reset."""

    def __init__(
        self, dataset: TerrainMotionDataset, num_envs: int, device: str | torch.device = "cpu"
    ):
        self.device = torch.device(device)
        self.dataset = TerrainMotionDataset(
            dataset.root_state.to(self.device),
            dataset.terrain_boxes.to(self.device),
            dataset.clip_starts.to(self.device),
            dataset.clip_lengths.to(self.device),
            dataset.directions.to(self.device),
            names=dataset.names,
            train_variants=dataset.train_variants,
            test_variants=dataset.test_variants,
        )
        self.frames = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.clip_ids = torch.zeros_like(self.frames)
        self.terrain_variants = torch.zeros_like(self.frames)
        self.terrain_ids = torch.zeros_like(self.frames)
        self.boxes = padding_boxes(BOX_POOL_SIZE, self.device).expand(num_envs, -1, -1).clone()

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor, variants: torch.Tensor) -> None:
        """Reset selected rows and atomically bind their new terrain boxes."""
        if env_ids.ndim != 1 or frames.shape != env_ids.shape or variants.shape != env_ids.shape:
            raise ValueError("env_ids, frames and variants must have equal 1D shape")
        env_ids = env_ids.to(self.device)
        frames, variants = frames.to(self.device), variants.to(self.device)
        clip_ids = self.dataset.clip_ids(frames)
        if (variants < 0).any() or (variants >= self.dataset.terrain_boxes.shape[1]).any():
            raise ValueError("terrain variant out of range")
        self.frames[env_ids] = frames
        self.clip_ids[env_ids] = clip_ids
        self.terrain_variants[env_ids] = variants
        self.terrain_ids[env_ids] = clip_ids * self.dataset.terrain_boxes.shape[1] + variants
        self.boxes[env_ids] = self.dataset.terrain(clip_ids, variants).to(self.device)

    def reset_masked(
        self, frames: torch.Tensor, variants: torch.Tensor, reset_mask: torch.Tensor
    ) -> None:
        """Update fixed-width terrain rows without compacting a CUDA mask."""
        if frames.shape != self.frames.shape or variants.shape != self.frames.shape:
            raise ValueError("frames and variants must have shape (num_envs,)")
        if reset_mask.shape != self.frames.shape or reset_mask.dtype is not torch.bool:
            raise ValueError("reset_mask must be a bool tensor with shape (num_envs,)")
        clip_ids = self.dataset.clip_ids(frames)
        table_width = self.dataset.terrain_boxes.shape[1]
        terrain_ids = clip_ids * table_width + variants
        self.frames.copy_(torch.where(reset_mask, frames, self.frames))
        self.clip_ids.copy_(torch.where(reset_mask, clip_ids, self.clip_ids))
        self.terrain_variants.copy_(torch.where(reset_mask, variants, self.terrain_variants))
        self.terrain_ids.copy_(torch.where(reset_mask, terrain_ids, self.terrain_ids))
        fresh_boxes = self.dataset.terrain(clip_ids, variants)
        mask = reset_mask.reshape(-1, 1, 1)
        self.boxes.copy_(torch.where(mask, fresh_boxes, self.boxes))

    def step(self, env_ids: torch.Tensor | None = None) -> None:
        """Advance selected rows by one frame, clamped at their clip end."""
        rows = (
            torch.arange(self.frames.numel(), device=self.device)
            if env_ids is None
            else env_ids.to(self.device)
        )
        ends = (
            self.dataset.clip_starts.to(self.device)[self.clip_ids[rows]]
            + self.dataset.clip_lengths.to(self.device)[self.clip_ids[rows]]
            - 1
        )
        self.frames[rows] = torch.minimum(self.frames[rows] + 1, ends)

    def direction(self) -> torch.Tensor:
        return self.dataset.directions.to(self.device)[self.frames]


__all__ = [
    "BOX_POOL_SIZE",
    "DIRECTION_DIM",
    "TerrainMotionCommand",
    "TerrainMotionDataset",
    "displace_boxes",
]
