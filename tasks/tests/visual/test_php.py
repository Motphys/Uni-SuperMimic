import numpy as np

from unisupermimic_g1.visual.data.php import convert_pair, split_clips


def test_convert_holosoma_pair_and_split(tmp_path):
    frames, joints = 4, 29
    joint_pos = np.zeros((frames, 7 + joints), dtype=np.float32)
    joint_pos[:, 3] = 1.0
    joint_vel = np.zeros((frames, 6 + joints), dtype=np.float32)
    np.savez(
        tmp_path / "skill_motion.npz",
        fps=np.array(50.0),
        joint_names=np.array([f"joint_{i}" for i in range(joints)]),
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        vel_cmd=np.zeros((frames, 15), dtype=np.float32),
    )
    boxes = np.zeros((1, 2, 10), dtype=np.float32)
    boxes[..., 3] = 1.0
    boxes[..., 7:10] = 1.0
    np.save(tmp_path / "skill_terrain.npy", boxes)
    converted = convert_pair(
        str(tmp_path / "skill_motion.npz"), str(tmp_path / "skill_terrain.npy")
    )
    assert converted is not None
    assert converted["joint_pos"].shape == (frames, joints)
    assert converted["vel_cmd"].shape == (frames, 15)
    (tmp_path / "group__a.npz").write_bytes(b"x")
    (tmp_path / "group__b.npz").write_bytes(b"x")
    train, test = split_clips(str(tmp_path), str(tmp_path / "split"), every=2, offset=1)
    assert (train, test) == (2, 1)
