"""Pack converted clips into the current Uni-SuperMimic compact motion format."""

from __future__ import annotations

from pathlib import Path

import torch

from .terrain_motion import TerrainMotionDataset


def pack_motion_library(input_dir: str, output: str, *, expected_clips: int | None = None) -> Path:
    """Pack sorted converted clip NPZs into ``ref/names/starts/lengths`` payload."""
    dataset = TerrainMotionDataset.from_clip_directory(input_dir, expected_clips=expected_clips)
    names = [file.stem for file in sorted(Path(input_dir).expanduser().glob("*.npz"))]
    payload = {
        "ref": dataset.root_state.to(torch.float16).cpu(),
        "names": names,
        "starts": dataset.clip_starts.cpu().tolist(),
        "lengths": dataset.clip_lengths.cpu().tolist(),
    }
    target = Path(output).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, target)
    return target


__all__ = ["pack_motion_library"]
