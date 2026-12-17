#!/usr/bin/env python3
"""Validate local SuperVisualMimic NPZ clips and build compact motion packs.

No network access is performed. Point ``--source`` at a SuperVisualMimic
checkout, its ``data`` directory, or one dataset directory selected with
``--dataset``. Outputs are ``<dataset>_{train,test}.pt`` in ``--output-dir``.
"""

from __future__ import annotations

import argparse
import math
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

FPS = 50.0
NUM_JOINTS = 29
COMMAND_DIM = 15
TERRAIN_VARIANTS = 10
BOX_DIM = 10
DEFAULT_POOL_SIZE = 16
REF_DIM = 71
TRAIN_VARIANTS = tuple(range(8))
TEST_VARIANTS = (8, 9)
EXPECTED_COUNTS = {"parkour16": (1322, 296), "php5": (266, 30)}
_FIELDS = (
    "root_pos_w",
    "root_quat_w",
    "joint_pos",
    "root_lin_vel_w",
    "root_ang_vel_w",
    "joint_vel",
)


def _clip_files(source: Path, dataset: str, split: str) -> list[Path]:
    split_names = (split, "heldout") if split == "test" else (split,)
    for split_name in split_names:
        directory = source / split_name
        if directory.is_dir():
            files = sorted(directory.glob("*.npz"))
            if not files:
                raise ValueError(f"{directory}: no NPZ clips")
            return files
    raise FileNotFoundError(f"{source}: missing {split}/ directory")


def _shape(array: np.ndarray, shape: tuple[int | None, ...], path: Path, name: str) -> None:
    if array.ndim != len(shape) or any(
        expected is not None and actual != expected
        for actual, expected in zip(array.shape, shape, strict=True)
    ):
        raise ValueError(f"{path}: {name} has shape {array.shape}, expected {shape}")


def _read_clip(
    path: Path, variants: Sequence[int], pool_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    with np.load(path, allow_pickle=False) as clip:
        missing = {"fps", "joint_names", "vel_cmd", "terrain_boxes", *_FIELDS} - set(clip.files)
        if missing:
            raise ValueError(f"{path}: missing fields {sorted(missing)}")
        fps = clip["fps"]
        _shape(fps, (1,), path, "fps")
        if not math.isclose(float(fps[0]), FPS, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"{path}: expected {FPS:g} Hz, got {float(fps[0]):g}")
        raw_joint_names = clip["joint_names"]
        _shape(raw_joint_names, (NUM_JOINTS,), path, "joint_names")
        joint_names = [str(name) for name in raw_joint_names.tolist()]
        if len(set(joint_names)) != NUM_JOINTS:
            raise ValueError(f"{path}: expected {NUM_JOINTS} distinct joint names")
        joints = clip["joint_pos"]
        _shape(joints, (None, NUM_JOINTS), path, "joint_pos")
        frames = joints.shape[0]
        if frames < 2:
            raise ValueError(f"{path}: clips need at least two frames")
        arrays = {name: clip[name] for name in _FIELDS}
        for name, array in arrays.items():
            width = (
                NUM_JOINTS
                if name in ("joint_pos", "joint_vel")
                else (4 if name == "root_quat_w" else 3)
            )
            _shape(array, (frames, width), path, name)
            if not np.isfinite(array).all():
                raise ValueError(f"{path}: {name} contains non-finite values")
        command = clip["vel_cmd"]
        _shape(command, (frames, COMMAND_DIM), path, "vel_cmd")
        if (
            not np.isfinite(command).all()
            or not np.allclose(command, np.round(command), atol=1e-6, rtol=0.0)
            or not np.all((command >= 0.0) & (command <= 1.0))
            or not np.allclose(command.sum(axis=1), 1.0, atol=1e-6, rtol=0.0)
        ):
            raise ValueError(f"{path}: vel_cmd must be one-hot on every frame")
        boxes = clip["terrain_boxes"]
        _shape(boxes, (None, TERRAIN_VARIANTS, BOX_DIM), path, "terrain_boxes")
        if boxes.shape[0] > pool_size:
            raise ValueError(f"{path}: {boxes.shape[0]} boxes exceed pool size {pool_size}")
        if not np.isfinite(boxes).all():
            raise ValueError(f"{path}: terrain_boxes contains non-finite values")
        reference = np.concatenate([arrays[name] for name in _FIELDS], axis=1)
    compact = reference.astype(np.float16)
    if not np.isfinite(compact).all():
        raise ValueError(f"{path}: reference values exceed the fp16 range")
    terrain = np.zeros((pool_size, len(variants), BOX_DIM), dtype=np.float32)
    terrain[:, :, 2] = -1000.0
    terrain[:, :, 3] = 1.0
    terrain[:, :, 7:10] = 0.1
    terrain[: boxes.shape[0]] = boxes[:, variants].astype(np.float32)
    return compact, command.astype(np.float32), terrain, joint_names


def pack_split(
    source: Path,
    output: Path,
    *,
    dataset: str,
    split: str,
    variants: Sequence[int],
    pool_size: int = DEFAULT_POOL_SIZE,
    expected_count: int | None = None,
) -> Path:
    """Pack one train/test directory, retaining only the requested terrain variants."""
    if split not in ("train", "test"):
        raise ValueError(f"Unknown split {split!r}")
    if not variants or tuple(sorted(set(variants))) != tuple(variants):
        raise ValueError("variants must be non-empty, sorted, and unique")
    if any(variant < 0 or variant >= TERRAIN_VARIANTS for variant in variants):
        raise ValueError(f"variants must be in [0, {TERRAIN_VARIANTS})")
    if pool_size < 1:
        raise ValueError("pool_size must be positive")
    files = _clip_files(source, dataset, split)
    if expected_count is not None and len(files) != expected_count:
        raise ValueError(f"{source}/{split}: expected {expected_count} clips, found {len(files)}")

    references, commands, terrains = [], [], []
    names, starts, lengths = [], [], []
    joint_names: list[str] | None = None
    total_frames = 0
    for path in files:
        reference, command, terrain, clip_joint_names = _read_clip(path, variants, pool_size)
        if joint_names is None:
            joint_names = clip_joint_names
        elif clip_joint_names != joint_names:
            raise ValueError(f"{path}: joint order differs from the other clips")
        names.append(path.stem)
        starts.append(total_frames)
        lengths.append(reference.shape[0])
        total_frames += reference.shape[0]
        references.append(reference)
        commands.append(command)
        terrains.append(terrain.transpose(1, 0, 2))

    payload = {
        "format": 1,
        "dataset": dataset,
        "split": split,
        "fps": FPS,
        "variants": list(variants),
        "joint_names": joint_names,
        "ref": torch.from_numpy(np.concatenate(references)),
        "command": torch.from_numpy(np.concatenate(commands)),
        "terrain": torch.from_numpy(np.stack(terrains)),
        "names": names,
        "starts": starts,
        "lengths": lengths,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output.parent, prefix=output.name + ".", suffix=".tmp", delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(
        f"Saved {output}: {len(files)} clips, {total_frames} frames, "
        f"variants {list(variants)}, pool size {pool_size}"
    )
    return output


def resolve_dataset_source(source: Path, dataset: str) -> Path:
    """Resolve a checkout, data directory, or direct dataset directory."""
    if (source / "train").is_dir():
        return source
    for candidate in (source / dataset, source / "data" / dataset):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Could not find {dataset} under {source} (or its data/ directory)")


def prepare_assets(
    source: Path,
    output_dir: Path,
    *,
    datasets: Sequence[str] = tuple(EXPECTED_COUNTS),
    pool_size: int = DEFAULT_POOL_SIZE,
    expected_counts: dict[str, tuple[int, int]] | None = None,
) -> list[Path]:
    """Validate and pack selected datasets without accessing the network."""
    counts = EXPECTED_COUNTS if expected_counts is None else expected_counts
    outputs = []
    for dataset in datasets:
        if dataset not in EXPECTED_COUNTS:
            raise ValueError(f"Unknown dataset {dataset!r}")
        dataset_source = resolve_dataset_source(source, dataset)
        train_count, test_count = counts.get(dataset, (None, None))
        for split, variants, expected in (
            ("train", TRAIN_VARIANTS, train_count),
            ("test", TEST_VARIANTS, test_count),
        ):
            outputs.append(
                pack_split(
                    dataset_source,
                    output_dir / f"{dataset}_{split}.pt",
                    dataset=dataset,
                    split=split,
                    variants=variants,
                    pool_size=pool_size,
                    expected_count=expected,
                )
            )
    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Existing local NPZ assets")
    parser.add_argument("--output-dir", type=Path, default=Path("data/library"))
    parser.add_argument("--dataset", choices=(*EXPECTED_COUNTS, "all"), default="all")
    parser.add_argument("--pool-size", type=int, default=DEFAULT_POOL_SIZE)
    args = parser.parse_args(argv)
    datasets = tuple(EXPECTED_COUNTS) if args.dataset == "all" else (args.dataset,)
    prepare_assets(args.source, args.output_dir, datasets=datasets, pool_size=args.pool_size)


if __name__ == "__main__":
    main()
