from types import SimpleNamespace

import numpy as np
import pytest
import torch

from unisupermimic.contracts.geometry import quat_to_mat
from unisupermimic_g1.visual.data.terrain_motion import TerrainMotionCommand, TerrainMotionDataset
from unisupermimic_g1.visual.perception.sensing import SensorHistory
from unisupermimic_g1.visual.unilab_env import (
    VisualParkourCommandCfg,
    _sample_terrain_variants,
    _validate_motion_terrain_source,
)


def _dataset():
    lengths = torch.tensor([3, 2])
    return TerrainMotionDataset(
        root_state=torch.zeros(5, 71),
        terrain_boxes=torch.zeros(2, 10, 16, 10),
        clip_starts=torch.tensor([0, 3]),
        clip_lengths=lengths,
        directions=torch.zeros(5, 15),
    )


def test_visual_command_enables_official_return_sampler_by_default():
    cfg = VisualParkourCommandCfg(motion_files=["motion.pt"], mjcf_path="g1.xml")
    assert cfg.return_sampler is not None
    assert cfg.return_sampler.horizon == 20
    assert cfg.return_sampler.memory == 256


def test_clip_boundaries_and_selected_reset():
    dataset = _dataset()
    command = TerrainMotionCommand(dataset, 2)
    command.reset(torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([1, 8]))
    assert command.clip_ids.tolist() == [0, 1]
    assert command.terrain_ids.tolist() == [1, 18]
    command.step()
    assert command.frames.tolist() == [2, 4]


def test_eval_variant_sampling_uses_only_the_active_variant_table():
    torch.manual_seed(3)
    variants = _sample_terrain_variants(torch.tensor([8, 9]), 256)
    assert set(variants.tolist()) == {8, 9}


def test_motion_and_terrain_reference_states_must_share_quantized_source():
    dataset = _dataset()
    dataset.root_state[:, 3] = 1.0
    dataset.root_state[:, 7:] = torch.linspace(-2.0, 2.0, 64).repeat(5, 1)
    packed = dataset.root_state.half().float()
    motion = SimpleNamespace(
        root_p=packed[:, :3],
        root_R=quat_to_mat(packed[:, 3:7]),
        q=packed[:, 7:36],
        root_v=packed[:, 36:39],
        root_w=packed[:, 39:42],
        qd=packed[:, 42:71],
    )

    _validate_motion_terrain_source(motion, dataset)

    motion.root_p = motion.root_p.clone()
    motion.root_p[2, 0] += 0.01
    with pytest.raises(ValueError, match="do not contain the same reference states"):
        _validate_motion_terrain_source(motion, dataset)


def test_clip_directory_parks_unused_boxes_underground(tmp_path):
    frames = 2
    np.savez(
        tmp_path / "clip.npz",
        fps=np.array(50.0),
        root_pos_w=np.zeros((frames, 3), dtype=np.float32),
        root_quat_w=np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (frames, 1)),
        root_lin_vel_w=np.zeros((frames, 3), dtype=np.float32),
        root_ang_vel_w=np.zeros((frames, 3), dtype=np.float32),
        joint_pos=np.zeros((frames, 29), dtype=np.float32),
        joint_vel=np.zeros((frames, 29), dtype=np.float32),
        terrain_boxes=np.zeros((1, 10, 10), dtype=np.float32),
        vel_cmd=np.zeros((frames, 15), dtype=np.float32),
    )
    dataset = TerrainMotionDataset.from_clip_directory(str(tmp_path))
    assert torch.equal(dataset.terrain_boxes[0, :, 1:, 2], torch.full((10, 15), -1000.0))


def _sensor_sample(value: float, batch: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.full((batch, 7), value), torch.full((batch, 3), value)


def test_sensor_history_reads_only_t_minus_three_or_four_per_row():
    torch.manual_seed(4)
    sensor = SensorHistory((3, 4))
    sensor.begin(*_sensor_sample(0.0))
    for value in range(1, 5):
        sensor.advance(*_sensor_sample(float(value)))

    choices = []
    for _ in range(16):
        aux, joints, _ = sensor.read()
        choices.append(aux[:, 0])
        assert torch.equal(aux[:, 0], joints[:, 0])
        assert torch.all((aux[:, 0] == 0.0) | (aux[:, 0] == 1.0))
    sampled = torch.stack(choices)
    assert (sampled == 0.0).any(dim=0).all()
    assert (sampled == 1.0).any(dim=0).all()
    assert (sampled[:, 0] != sampled[:, 1]).any()


def test_sensor_history_reset_pads_rows_and_redraws_only_their_noise():
    torch.manual_seed(7)
    sensor = SensorHistory((3, 4))
    sensor.begin(*_sensor_sample(0.0, batch=2))
    for value in range(1, 5):
        sensor.advance(*_sensor_sample(float(value), batch=2))
    _, _, old_noise = sensor.read()

    aux, joints = _sensor_sample(9.0, batch=2)
    sensor.reset(aux, joints, torch.tensor([True, False]))
    for _ in range(8):
        reset_aux, reset_joints, noise = sensor.read()
        assert reset_aux[0, 0].item() == 9.0
        assert reset_joints[0, 0].item() == 9.0
        assert noise.shape == (2, 7)
        assert not torch.equal(noise[0], old_noise[0])
        assert torch.equal(noise[1], old_noise[1])


def test_sensor_history_nonreset_rows_advance_each_physics_sample():
    sensor = SensorHistory((3, 3))
    sensor.begin(*_sensor_sample(0.0, batch=1))
    for value in range(1, 5):
        sensor.advance(*_sensor_sample(float(value), batch=1))
    first, _, _ = sensor.read()
    sensor.advance(*_sensor_sample(5.0, batch=1))
    second, _, _ = sensor.read()
    assert first[0, 0].item() == 1.0
    assert second[0, 0].item() == 2.0
