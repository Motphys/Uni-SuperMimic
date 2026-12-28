import numpy as np

from unisupermimic_g1.visual.data.validate import validate_split


def test_validate_split_checks_official_schema(tmp_path):
    np.savez(
        tmp_path / "clip.npz",
        fps=np.array(50.0),
        root_pos_w=np.zeros((3, 3)),
        root_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
        joint_pos=np.zeros((3, 29)),
        joint_vel=np.zeros((3, 29)),
        terrain_boxes=np.zeros((2, 10, 10)),
    )
    summary = validate_split(tmp_path, expected_clips=1, expected_variants=10)
    assert summary.clips == 1 and summary.frames == 3
