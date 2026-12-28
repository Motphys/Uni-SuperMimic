"""Dataset split and schema validation without loading object arrays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SplitSummary:
    """Validated clip counts and frame totals for one split."""

    path: Path
    clips: int
    frames: int
    variants: int


def validate_split(
    path: str | Path, *, expected_clips: int | None = None, expected_variants: int | None = None
) -> SplitSummary:
    """Validate every converted clip in a split directory."""
    directory = Path(path).expanduser()
    files = sorted(directory.glob("*.npz"))
    if not files:
        raise ValueError(f"no converted clips found in {directory}")
    if expected_clips is not None and len(files) != expected_clips:
        raise ValueError(f"{directory}: expected {expected_clips} clips, found {len(files)}")
    frames = 0
    variants: int | None = None
    for file in files:
        with np.load(file, allow_pickle=False) as clip:
            required = {
                "fps",
                "root_pos_w",
                "root_quat_w",
                "joint_pos",
                "joint_vel",
                "terrain_boxes",
            }
            missing = sorted(required - set(clip.files))
            if missing:
                raise ValueError(f"{file}: missing fields {missing}")
            fps = float(np.asarray(clip["fps"]).reshape(()))
            if not np.isclose(fps, 50.0):
                raise ValueError(f"{file}: expected 50 Hz, got {fps}")
            joint_pos, joint_vel = clip["joint_pos"], clip["joint_vel"]
            if (
                joint_pos.ndim != 2
                or joint_pos.shape[1] != 29
                or joint_vel.shape != joint_pos.shape
            ):
                raise ValueError(f"{file}: expected joint arrays (frames,29)")
            boxes = clip["terrain_boxes"]
            if boxes.ndim != 3 or boxes.shape[-1] != 10:
                raise ValueError(f"{file}: terrain_boxes must be (boxes,variants,10)")
            clip_variants = int(boxes.shape[1])
            if expected_variants is not None and clip_variants != expected_variants:
                raise ValueError(
                    f"{file}: expected {expected_variants} terrain variants, got {clip_variants}"
                )
            if variants is None:
                variants = clip_variants
            elif variants != clip_variants:
                raise ValueError(f"{file}: variant count differs from other clips")
            frames += int(joint_pos.shape[0])
    assert variants is not None
    return SplitSummary(directory, len(files), frames, variants)


__all__ = ["SplitSummary", "validate_split"]
