"""Synthetic Parkour/PHP asset packing and visual MotionLib tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from tools.prepare_parkour_assets import pack_split, prepare_assets

from unisupermimic.contracts.geometry import matvec, quat_to_mat
from unisupermimic_g1.visual.motion import GOAL_DIM, VisualMotionLib


class _FakeKinematics:
    def to(self, device):
        return self

    def forward(self, p, rotation, v, w, q, qd):
        del q, qd
        return p[:, None], rotation[:, None], v[:, None], w[:, None]


def _write_clip(directory: Path, name: str, frames: int, seed: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    time = np.arange(frames, dtype=np.float32)
    joints = time[:, None] * 0.001 + np.arange(29, dtype=np.float32)[None] * 0.01
    command = np.zeros((frames, 15), dtype=np.float32)
    command[np.arange(frames), (np.arange(frames) + seed) % 15] = 1.0
    boxes = np.zeros((2, 10, 10), dtype=np.float32)
    boxes[..., 3] = 1.0
    boxes[..., 7:10] = (0.5, 1.0, 0.2)
    for box in range(2):
        for variant in range(10):
            boxes[box, variant, :3] = (seed * 100 + variant * 10 + box, variant, 0.1)
    path = directory / f"{name}.npz"
    np.savez(
        path,
        fps=np.array([50.0], dtype=np.float32),
        joint_names=np.array([f"joint_{index}" for index in range(29)]),
        root_pos_w=np.stack((time * 0.02, time * -0.01, time * 0 + 0.8), axis=1),
        root_quat_w=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (frames, 1)),
        root_lin_vel_w=np.stack((time * 0 + 1.0, time * 0 + 2.0, time * 0 + 3.0), axis=1),
        root_ang_vel_w=np.stack((time * 0 + 0.1, time * 0 + 0.2, time * 0 + 0.3), axis=1),
        joint_pos=joints,
        joint_vel=-joints * 0.5,
        terrain_boxes=boxes,
        vel_cmd=command,
    )
    return path


def _make_source(root: Path) -> Path:
    source = root / "data" / "php5"
    _write_clip(source / "train", "train_a", 50, 1)
    _write_clip(source / "train", "train_b", 60, 2)
    _write_clip(source / "test", "test_a", 55, 3)
    return source


@pytest.fixture(scope="module")
def packed(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, VisualMotionLib, VisualMotionLib]:
    root = tmp_path_factory.mktemp("visual_assets")
    source = _make_source(root)
    prepare_assets(
        root,
        root / "packed",
        datasets=("php5",),
        pool_size=4,
        expected_counts={"php5": (2, 1)},
    )
    train = VisualMotionLib(root / "packed" / "php5_train.pt", _FakeKinematics(), "cpu")
    test = VisualMotionLib(root / "packed" / "php5_test.pt", _FakeKinematics(), "cpu")
    return source, train, test


def test_compact_metadata_commands_and_fk(
    packed: tuple[Path, VisualMotionLib, VisualMotionLib],
) -> None:
    _, motion, _ = packed
    assert motion.bin_frames == 10
    assert motion.bin_start.tolist()[:5] == [
        (index * (motion.num_frames - 2)) // motion.num_bins for index in range(5)
    ]
    assert motion.names == ["train_a", "train_b"]
    assert motion.clip_start.tolist() == [0, 50]
    assert motion.clip_len.tolist() == [50, 60]
    assert motion.clip_end.tolist() == [49, 109]
    assert motion.num_frames == 110
    assert motion.command.shape == (110, 15)
    assert motion.direction is motion.command
    assert torch.equal(motion.command.sum(dim=1), torch.ones(110))
    assert motion.command[0].argmax().item() == 1
    assert motion.command[50].argmax().item() == 2

    frames = torch.tensor([0, 50, 109])
    state = motion.ref_state(frames)
    assert [tuple(value.shape) for value in state] == [
        (3, 3),
        (3, 3, 3),
        (3, 3),
        (3, 3),
        (3, 29),
        (3, 29),
    ]
    assert torch.allclose(state[0][0], torch.tensor([0.0, 0.0, 0.8]), atol=1e-3)
    body_state = motion.body_state(frames)
    assert body_state[0].shape == (3, 1, 3)
    assert torch.equal(body_state[0][:, 0], state[0])
    assert torch.equal(body_state[1][:, 0], state[1])


def test_train_test_terrain_variant_isolation(
    packed: tuple[Path, VisualMotionLib, VisualMotionLib],
) -> None:
    source, train, test = packed
    assert train.variants.tolist() == list(range(8))
    assert test.variants.tolist() == [8, 9]
    assert train.terrain_table.shape == (16, 4, 10)
    assert test.terrain_table.shape == (2, 4, 10)
    train_boxes = np.load(source / "train" / "train_a.npz")["terrain_boxes"]
    test_boxes = np.load(source / "test" / "test_a.npz")["terrain_boxes"]
    assert torch.allclose(train.terrain_table[0, :2], torch.from_numpy(train_boxes[:, 0]))
    assert torch.allclose(train.terrain_table[7, :2], torch.from_numpy(train_boxes[:, 7]))
    assert torch.allclose(test.terrain_table[0, :2], torch.from_numpy(test_boxes[:, 8]))
    assert torch.allclose(test.terrain_table[1, :2], torch.from_numpy(test_boxes[:, 9]))
    assert torch.all(train.terrain_table[0, 2:, 2] == -1000.0)
    assert torch.equal(
        train.terrain_for(torch.tensor([1]), torch.tensor([7]))[0, :2],
        train.terrain_table[15, :2],
    )
    with pytest.raises(ValueError, match="variant"):
        train.terrain_for(torch.tensor([0]), torch.tensor([8]))


def test_svm_goal_layout_boundaries_and_robot_root(
    packed: tuple[Path, VisualMotionLib, VisualMotionLib],
) -> None:
    _, motion, _ = packed
    frames = torch.tensor([0, 10, 50])
    window = motion.goal_window_indices(frames)
    assert window[0].tolist() == [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]
    assert window[1].tolist() == [10, 15, 20, 25, 30, 35, 40, 45, 49, 49]
    assert window[2].tolist() == [50, 55, 60, 65, 70, 75, 80, 85, 90, 95]

    angle = torch.tensor(torch.pi / 2)
    robot_quat = torch.tensor([[torch.cos(angle / 2), 0.0, 0.0, torch.sin(angle / 2)]]).expand(
        3, -1
    )
    robot_pos = torch.tensor([[100.0, -50.0, 2.0]]).expand(3, -1)
    goal = motion.motion_goal(frames, robot_pos, robot_quat)
    assert goal.shape == (3, GOAL_DIM) == (3, 670)
    expected_content = torch.cat((motion.q[window], motion.qd[window]), dim=-1).flatten(1)
    assert torch.allclose(goal[:, :580], expected_content, atol=2e-3)

    target = motion.root_p[window]
    rotation = quat_to_mat(robot_quat)
    expected_pos = matvec(rotation.transpose(-1, -2)[:, None], target - robot_pos[:, None]).flatten(
        1
    )
    expected_rotation = rotation.transpose(-1, -2)[:, None].expand(3, 10, 3, 3)
    assert torch.allclose(goal[:, 580:610], expected_pos, atol=2e-3)
    assert torch.allclose(goal[:, 610:], expected_rotation[..., :2, :].flatten(1), atol=2e-3)

    reference_goal = motion.svm_goal(torch.tensor([0]))
    assert torch.allclose(reference_goal[0, 580:583], torch.zeros(3), atol=1e-6)
    identity_6d = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    assert torch.allclose(reference_goal[0, 610:616], identity_6d, atol=1e-6)
    with pytest.raises(ValueError, match="together"):
        motion.motion_goal(frames, robot_pos)


def test_npz_validation_and_official_count_check(tmp_path: Path) -> None:
    source = _make_source(tmp_path)
    with pytest.raises(ValueError, match="expected 266 clips, found 2"):
        prepare_assets(tmp_path, tmp_path / "official", datasets=("php5",))

    path = source / "train" / "train_a.npz"
    with np.load(path) as clip:
        values = {name: clip[name] for name in clip.files}
    values["fps"] = np.array([30.0])
    np.savez(path, **values)
    with pytest.raises(ValueError, match="expected 50 Hz"):
        pack_split(
            source,
            tmp_path / "bad.pt",
            dataset="php5",
            split="train",
            variants=(0, 1),
            pool_size=4,
            expected_count=2,
        )
