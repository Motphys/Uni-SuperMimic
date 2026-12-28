import numpy as np
import torch

from unisupermimic_g1.visual.data.pack import pack_motion_library


def test_pack_motion_library_writes_current_compact_contract(tmp_path):
    np.savez(
        tmp_path / "a.npz",
        fps=np.array(50.0),
        root_pos_w=np.zeros((2, 3)),
        root_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        root_lin_vel_w=np.zeros((2, 3)),
        root_ang_vel_w=np.zeros((2, 3)),
        joint_pos=np.zeros((2, 29)),
        joint_vel=np.zeros((2, 29)),
        terrain_boxes=np.zeros((1, 10, 10)),
        vel_cmd=np.zeros((2, 15)),
    )
    output = pack_motion_library(str(tmp_path), str(tmp_path / "library.pt"), expected_clips=1)
    payload = torch.load(output, weights_only=True)
    assert payload["ref"].shape == (2, 71)
    assert payload["lengths"] == [2]
