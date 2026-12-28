"""Safe PHP motion/terrain conversion and deterministic train/test splitting.

The converter accepts the released Holosoma or PHP tracking NPZ layout and
writes one clip per file. It never uses pickle and validates terrain/motion
shapes before producing output.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np

_MOTION_SUFFIX = "_motion.npz"
_TERRAIN_SUFFIX = "_terrain.npy"
_LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_ARM = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
)
_G1_JOINT_NAMES = tuple(
    f"{name}_joint"
    for name in (
        *(f"left_{joint}" for joint in _LEG),
        *(f"right_{joint}" for joint in _LEG),
        "waist_yaw",
        "waist_roll",
        "waist_pitch",
        *(f"left_{joint}" for joint in _ARM),
        *(f"right_{joint}" for joint in _ARM),
    )
)
_TRACKING_ORDER = np.array(
    (
        0,
        6,
        12,
        1,
        7,
        13,
        2,
        8,
        14,
        3,
        9,
        15,
        22,
        4,
        10,
        16,
        23,
        5,
        11,
        17,
        24,
        18,
        25,
        19,
        26,
        20,
        27,
        21,
        28,
    )
)


def _continuous_quat(quat: np.ndarray) -> np.ndarray:
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    flips = np.sum(quat[1:] * quat[:-1], axis=-1) < 0.0
    signs = np.where(np.cumsum(flips) % 2 == 1, -1.0, 1.0)
    quat = np.concatenate((quat[:1], quat[1:] * signs[:, None]))
    return quat if quat[0, 0] >= 0.0 else -quat


def _read_holosoma(motion: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    joint_pos, joint_vel = motion["joint_pos"], motion["joint_vel"]
    names = motion["joint_names"]
    joints = len(names)
    if joint_pos.shape[1] != 7 + joints or joint_vel.shape[1] != 6 + joints:
        raise ValueError("motion is not in Holosoma layout")
    return {
        "joint_names": _G1_JOINT_NAMES,
        "root_pos_w": joint_pos[:, :3],
        "root_quat_w": joint_pos[:, 3:7],
        "root_lin_vel_w": joint_vel[:, :3],
        "root_ang_vel_w": joint_vel[:, 3:6],
        "joint_pos": joint_pos[:, 7:],
        "joint_vel": joint_vel[:, 6:],
    }


def _read_tracking(motion: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    if motion["joint_pos"].shape[1] != len(_TRACKING_ORDER):
        raise ValueError("motion is not in PHP tracking layout")
    joint_pos = np.empty_like(motion["joint_pos"])
    joint_vel = np.empty_like(motion["joint_vel"])
    joint_pos[:, _TRACKING_ORDER] = motion["joint_pos"]
    joint_vel[:, _TRACKING_ORDER] = motion["joint_vel"]
    return {
        "joint_names": _G1_JOINT_NAMES,
        "root_pos_w": motion["body_pos_w"][:, 0],
        "root_quat_w": motion["body_quat_w"][:, 0],
        "root_lin_vel_w": motion["body_lin_vel_w"][:, 0],
        "root_ang_vel_w": motion["body_ang_vel_w"][:, 0],
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
    }


def deepest_sink(body_pos_w: np.ndarray, boxes: np.ndarray) -> float:
    """Return maximum penetration of body origins into any terrain box."""
    if boxes.shape[0] == 0:
        return float("-inf")
    points = body_pos_w.reshape(-1, 1, 1, 3).astype(np.float64)
    offset = points - boxes[None, :, :, 0:3]
    w, xyz = boxes[None, :, :, 3:4], -boxes[None, :, :, 4:7]
    twist = 2.0 * np.cross(xyz, offset)
    local = offset + w * twist + np.cross(xyz, twist)
    inside = boxes[None, :, :, 7:10] / 2.0 - np.abs(local)
    return float(inside.min(axis=-1).max())


def convert_pair(
    motion_path: str, terrain_path: str, max_sink: float | None = None
) -> dict[str, np.ndarray] | None:
    """Convert one official motion/terrain pair, or reject excessive sinking."""
    with np.load(motion_path, allow_pickle=False) as motion:
        reader = _read_holosoma if "joint_names" in motion.files else _read_tracking
        fields = reader(motion)
        fps = np.asarray(motion["fps"])
        vel_cmd = motion["vel_cmd"].astype(np.float32) if "vel_cmd" in motion.files else None
        body_pos = motion["body_pos_w"] if "body_pos_w" in motion.files else None
    boxes = np.load(terrain_path, allow_pickle=False)
    if boxes.ndim != 3 or boxes.shape[-1] != 10:
        raise ValueError(f"{terrain_path}: expected (boxes, variants, 10)")
    if max_sink is not None and body_pos is not None and deepest_sink(body_pos, boxes) > max_sink:
        return None
    root_quat = _continuous_quat(fields["root_quat_w"])
    output = {
        "fps": fps.astype(np.float64),
        **fields,
        "root_quat_w": root_quat,
        "terrain_boxes": boxes.astype(np.float32),
    }
    if vel_cmd is not None:
        if (
            vel_cmd.ndim != 2
            or vel_cmd.shape[0] != output["joint_pos"].shape[0]
            or vel_cmd.shape[1] != 15
        ):
            raise ValueError("vel_cmd must have shape (frames, 15)")
        output["vel_cmd"] = vel_cmd
    return output


def convert_directory(
    input_dir: str,
    output_dir: str,
    prefix: str,
    *,
    max_sink: float | None = None,
    overwrite: bool = False,
) -> int:
    """Convert every paired ``*_motion.npz`` file and return converted count."""
    source = os.path.expanduser(input_dir)
    motions = sorted(glob.glob(os.path.join(source, f"*{_MOTION_SUFFIX}")))
    if not motions:
        raise ValueError(f"no *{_MOTION_SUFFIX} files in {source}")
    target_dir = Path(output_dir).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)
    converted = 0
    for motion_path in motions:
        name = os.path.basename(motion_path)[: -len(_MOTION_SUFFIX)]
        terrain_path = motion_path[: -len(_MOTION_SUFFIX)] + _TERRAIN_SUFFIX
        target = target_dir / f"{prefix}__{name}.npz"
        if target.exists() and not overwrite:
            continue
        arrays = convert_pair(motion_path, terrain_path, max_sink=max_sink)
        if arrays is not None:
            np.savez(target, **arrays)
            converted += 1
    return converted


def split_clips(
    input_dir: str, output_dir: str, *, every: int = 10, offset: int = 4
) -> tuple[int, int]:
    """Create deterministic relative symlinks with group-stratified holdout."""
    if every <= 0 or not 0 <= offset < every:
        raise ValueError("split requires every > 0 and 0 <= offset < every")
    source = Path(input_dir).expanduser().resolve()
    target = Path(output_dir).expanduser().resolve()
    clips = sorted(source.glob("*.npz"))
    if not clips:
        raise ValueError(f"no .npz clips in {source}")
    counts = [0, 0]
    groups: dict[str, list[Path]] = {}
    for clip in clips:
        groups.setdefault(clip.name.split("__", 1)[0], []).append(clip)
    for group, members in groups.items():
        for index, clip in enumerate(members):
            split = "test" if index % every == offset else "train"
            destination = target / split / clip.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.is_symlink() or destination.exists():
                destination.unlink()
            destination.symlink_to(os.path.relpath(clip, destination.parent))
            counts[split == "test"] += 1
        del group
    return counts[0], counts[1]


__all__ = ["convert_directory", "convert_pair", "deepest_sink", "split_clips"]
