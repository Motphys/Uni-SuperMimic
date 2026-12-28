"""Asset-free numerical tests for the G1 SuperMimic task modules."""

from __future__ import annotations

import csv

import pytest
import torch

from unisupermimic.contracts import SuperMimicMdp
from unisupermimic.contracts.codec import FloatingBaseCodec
from unisupermimic.contracts.geometry import mat_to_quat
from unisupermimic_g1.kinematics import G1Kinematics
from unisupermimic_g1.mdp import (
    GOAL_FRAME_DIM,
    INV_DIM,
    MAX_STEP_REWARD,
    MDP,
    WM_GOAL_FRAME_DIM,
    RewardCfg,
)
from unisupermimic_g1.motion import CONTROL_DT, MotionLib
from unisupermimic_g1.robot import (
    G1_JOINT_NAMES,
    TRACKED_BODIES,
    action_scale,
    default_joint_pos_list,
    motor_of,
)


def _write_model(path) -> None:
    inertial = '<inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>'
    lines = [
        "<mujoco>",
        '<compiler angle="radian"/>',
        "<worldbody>",
        '<body name="pelvis">',
        inertial,
        '<freejoint name="root"/>',
    ]
    axes = ("1 0 0", "0 1 0", "0 0 1")
    for index, joint_name in enumerate(G1_JOINT_NAMES):
        body_name = (
            TRACKED_BODIES[index + 1] if index + 1 < len(TRACKED_BODIES) else f"link_{index}"
        )
        lines.append(f'<body name="{body_name}" pos="0.01 0.02 -0.03">')
        lines.append(inertial)
        lines.append(
            f'<joint name="{joint_name}" type="hinge" axis="{axes[index % 3]}" range="-2 2"/>'
        )
    lines.extend(["</body>"] * (len(G1_JOINT_NAMES) + 1))
    lines.extend(("</worldbody>", "</mujoco>"))
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_clip(path, source_frames: int) -> None:
    default_q = default_joint_pos_list()
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        for index in range(source_frames):
            time = index / 30.0
            joints = [value + 0.001 * index for value in default_q]
            writer.writerow((time, 0.1 * time, 0.76, 0.0, 0.0, 0.0, 1.0, *joints))


def _codec() -> FloatingBaseCodec:
    """A fresh task codec for one MDP, as the command term builds it (unstructured)."""
    return FloatingBaseCodec(len(G1_JOINT_NAMES))


@pytest.fixture(scope="module")
def library(tmp_path_factory) -> tuple[G1Kinematics, MotionLib, MDP]:
    root = tmp_path_factory.mktemp("supermimic_numeric")
    model_path = root / "g1.xml"
    first_clip = root / "first.csv"
    second_clip = root / "second.csv"
    _write_model(model_path)
    _write_clip(first_clip, 62)
    _write_clip(second_clip, 5)
    kin = G1Kinematics(str(model_path), "cpu")
    motion = MotionLib([str(first_clip), str(second_clip)], kin, "cpu")
    mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list()), _codec())
    return kin, motion, mdp


def test_robot_constants_and_kinematics(library) -> None:
    kin, _, _ = library
    assert len(G1_JOINT_NAMES) == 29
    assert len(TRACKED_BODIES) == 14
    assert motor_of("left_hip_pitch_joint") == (88.0, 32.0, 0.010177520)
    assert action_scale("left_wrist_pitch_joint") > 0
    defaults = default_joint_pos_list()
    assert defaults[0] == -0.312
    assert defaults[3] == 0.669
    assert defaults[4] == -0.363

    position = torch.tensor([[1.0, 2.0, 3.0]])
    rotation = torch.eye(3).unsqueeze(0)
    linear_velocity = torch.tensor([[0.4, 0.5, 0.6]])
    angular_velocity = torch.tensor([[0.1, 0.2, 0.3]])
    zeros = torch.zeros(1, 29)
    body_p, body_R, body_v, body_w = kin.forward(
        position,
        rotation,
        linear_velocity,
        angular_velocity,
        zeros,
        zeros,
        all_bodies=True,
    )
    offset = torch.tensor([0.01, 0.02, -0.03])
    expected_p = position[0] + 29 * offset
    expected_v = linear_velocity[0] + torch.cross(angular_velocity[0], 29 * offset, dim=0)
    pose_p, pose_R = kin.poses(position, rotation, zeros, all_bodies=True)
    torch.testing.assert_close(pose_p, body_p, rtol=0.0, atol=0.0)
    torch.testing.assert_close(pose_R, body_R, rtol=0.0, atol=0.0)
    assert body_p.shape == (1, 30, 3)
    torch.testing.assert_close(body_p[0, -1], expected_p)
    torch.testing.assert_close(body_v[0, -1], expected_v)
    torch.testing.assert_close(body_R, torch.eye(3).expand(1, 30, 3, 3))
    torch.testing.assert_close(body_w, angular_velocity.expand(1, 30, 3))


def test_pose_only_kinematics_matches_pose_gradients(library) -> None:
    kin, _, _ = library
    torch.manual_seed(7)
    position = torch.randn(2, 3, requires_grad=True)
    rotation = torch.eye(3).expand(2, -1, -1).clone().requires_grad_()
    joints = torch.randn(2, 29, requires_grad=True)
    zeros3 = torch.zeros(2, 3)
    zeros29 = torch.zeros(2, 29)

    pose = kin.poses(position, rotation, joints, all_bodies=True)
    sum(value.square().sum() for value in pose).backward()
    pose_grads = tuple(value.grad.clone() for value in (position, rotation, joints))
    position.grad = rotation.grad = joints.grad = None
    full = kin.forward(
        position,
        rotation,
        zeros3,
        zeros3,
        joints,
        zeros29,
        all_bodies=True,
    )[:2]
    sum(value.square().sum() for value in full).backward()

    for actual, expected in zip(pose, full, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    for actual, expected in zip(
        pose_grads, (position.grad, rotation.grad, joints.grad), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_selected_pose_kinematics_matches_full_pose_gradients(library) -> None:
    kin, _, _ = library
    torch.manual_seed(9)
    position = torch.randn(2, 3, requires_grad=True)
    rotation = torch.eye(3).expand(2, -1, -1).clone().requires_grad_()
    joints = torch.randn(2, 29, requires_grad=True)
    indices = (0, 6, 12, 6)

    selected = kin.poses_selected(position, rotation, joints, indices)
    sum(value.square().sum() for value in selected).backward()
    selected_grads = tuple(value.grad.clone() for value in (position, rotation, joints))
    position.grad = rotation.grad = joints.grad = None
    full = kin.poses(position, rotation, joints, all_bodies=True)
    expected = (full[0][:, indices], full[1][:, indices])
    sum(value.square().sum() for value in expected).backward()

    for actual, reference in zip(selected, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0.0, atol=0.0)
    for actual, reference in zip(
        selected_grads, (position.grad, rotation.grad, joints.grad), strict=True
    ):
        torch.testing.assert_close(actual, reference, rtol=0.0, atol=0.0)


def test_selected_pose_kinematics_preserves_empty_selection(library) -> None:
    kin, _, _ = library
    position = torch.randn(2, 3, requires_grad=True)
    rotation = torch.eye(3).expand(2, -1, -1).clone().requires_grad_()
    joints = torch.randn(2, 29, requires_grad=True)
    selected_position, selected_rotation = kin.poses_selected(position, rotation, joints, ())
    assert selected_position.shape == (2, 0, 3)
    assert selected_rotation.shape == (2, 0, 3, 3)
    (selected_position.sum() + selected_rotation.sum()).backward()
    torch.testing.assert_close(position.grad, torch.zeros_like(position))
    torch.testing.assert_close(rotation.grad, torch.zeros_like(rotation))
    torch.testing.assert_close(joints.grad, torch.zeros_like(joints))


def test_motion_resampling_fk_and_bins(library) -> None:
    _, motion, _ = library
    assert motion.num_frames == 109
    assert motion.clip_len.tolist() == [102, 7]
    assert motion.clip_start.tolist() == [0, 102]
    assert motion.clip_end.tolist() == [101, 108]
    assert motion.bin_start.tolist() == [0, 50, 100, 102]
    assert motion.bin_clip.tolist() == [0, 0, 0, 1]
    assert motion.frame_bin[torch.tensor([0, 49, 50, 99, 100, 101, 102])].tolist() == [
        0,
        0,
        1,
        1,
        2,
        2,
        3,
    ]
    assert motion.body_p.shape == (109, 14, 3)
    assert motion.body_R.shape == (109, 14, 3, 3)
    assert motion.body_v.shape == (109, 14, 3)
    assert motion.body_w.shape == (109, 14, 3)

    torch.testing.assert_close(motion.root_p[1], torch.tensor([0.02, 0.002, 0.76]))
    torch.testing.assert_close(motion.root_v[1], torch.tensor([1.0, 0.1, 0.0]))
    torch.testing.assert_close(motion.q[1, 0], torch.tensor(default_joint_pos_list()[0] + 0.0006))
    torch.testing.assert_close(motion.qd[1], torch.full((29,), 0.03))
    torch.testing.assert_close(motion.root_w, torch.zeros_like(motion.root_w))


def test_compact_library_matches_full_motion(library, tmp_path) -> None:
    from unisupermimic_g1.motion import (
        compact_motion_clip_count,
    )

    kin, motion, mdp = library
    reference = torch.cat(
        (
            motion.root_p,
            mat_to_quat(motion.root_R),
            motion.q,
            motion.root_v,
            motion.root_w,
            motion.qd,
        ),
        dim=-1,
    )
    path = tmp_path / "compact.pt"
    torch.save(
        {
            "ref": reference,
            "names": motion.names,
            "starts": motion.clip_start.tolist(),
            "lengths": motion.clip_len.tolist(),
        },
        path,
    )
    compact = MotionLib([str(path)], kin, "cpu")
    # The goal window is an MDP property now (``goal`` takes no frame count):
    # both MDPs are built with the 4-frame window the query used to pass.
    compact_mdp = MDP(kin, compact, mdp.default_q, _codec(), goal_frames=4)
    window_mdp = MDP(kin, motion, mdp.default_q, _codec(), goal_frames=4)
    frames = torch.tensor([0, 49, 100, 105])
    state = motion.ref_state(frames)
    aux = MDP.aux(frames)

    assert compact_motion_clip_count(str(path)) == 2
    assert compact.num_bins == motion.num_bins
    assert compact.frame_bin.tolist() == motion.frame_bin.tolist()
    torch.testing.assert_close(compact_mdp.goal(state, aux), window_mdp.goal(state, aux))
    for actual, expected in zip(compact.body_state(frames), motion.body_state(frames)):
        torch.testing.assert_close(actual, expected)
    for actual, expected in zip(compact.ref_state(frames), motion.ref_state(frames)):
        torch.testing.assert_close(actual, expected)
    action = torch.zeros((len(frames), 29))
    context = torch.zeros((len(frames), 33))
    torch.testing.assert_close(
        compact_mdp.reward(state, aux, action, action),
        window_mdp.reward(state, aux, action, action),
    )
    torch.testing.assert_close(
        compact_mdp.critic_features(state, aux, context),
        window_mdp.critic_features(state, aux, context),
    )

    frames_2d = frames.reshape(2, 2)
    for actual, expected in zip(compact.body_state(frames_2d), motion.body_state(frames_2d)):
        torch.testing.assert_close(actual, expected)
    for actual, expected in zip(compact.ref_state(frames_2d), motion.ref_state(frames_2d)):
        torch.testing.assert_close(actual, expected)


def test_goal_window_clamps_at_clip_boundaries(library) -> None:
    kin, motion, mdp = library
    frames = torch.tensor([100, 105])
    future = motion.future_frames(frames, 4)
    assert future.tolist() == [[101, 101, 101, 101], [106, 107, 108, 108]]
    state = motion.ref_state(frames)
    # ``goal`` reads the MDP's own window, so the 4-frame query is an MDP setting.
    window_mdp = MDP(kin, motion, mdp.default_q, _codec(), goal_frames=4)
    goal = window_mdp.goal(state, MDP.aux(frames))
    assert goal.shape == (2, 4 * GOAL_FRAME_DIM)
    torch.testing.assert_close(goal[0, :3], torch.tensor([0.02, 0.002, 0.0]))
    torch.testing.assert_close(goal[0, 3:6], goal[0, 76:79])


def test_observation_context_critic_and_clip_queries(library) -> None:
    _, motion, mdp = library
    assert isinstance(mdp, SuperMimicMdp)
    assert (mdp.codec.num_joints, mdp.obs_dim, mdp.context_dim) == (29, 93, 33)
    frames = torch.tensor([0, 102])
    state = motion.ref_state(frames)
    aux = MDP.aux(frames)
    previous_action = torch.zeros(2, 29)
    context = torch.zeros(2, 33)
    obs = mdp.observe(state, previous_action, context, aux)
    assert obs.shape == (2, 93)
    torch.testing.assert_close(obs[:, :3], torch.tensor([0.0, 0.0, -1.0]).expand(2, 3))
    torch.testing.assert_close(obs[:, 6:35], torch.zeros(2, 29), rtol=0, atol=1e-6)
    noisy = mdp.add_noise(obs)
    assert noisy.shape == obs.shape
    torch.testing.assert_close(noisy[:, 64:93], previous_action)

    context[0, 0] = 0.75
    context[0, 1:30] = 0.01
    context[0, 30:33] = 0.05
    normalized = mdp.normalize_context(context)
    torch.testing.assert_close(normalized[0], torch.cat((torch.zeros(1), torch.ones(32))))
    critic = mdp.critic_features(state, aux, normalized)
    assert critic.shape == (2, INV_DIM + WM_GOAL_FRAME_DIM * mdp.goal_frames + mdp.context_dim)

    query_frames = torch.tensor([0, 50, 100, 102, 108])
    info = mdp.clip_info(query_frames)
    assert info["clip_id"].tolist() == [0, 0, 0, 1, 1]
    assert info["clip_start"].tolist() == [0, 0, 0, 102, 102]
    assert info["clip_end"].tolist() == [101, 101, 101, 108, 108]
    assert info["frame_bin"].tolist() == [0, 1, 2, 3, 3]
    for actual, expected in zip(mdp.ref_state(aux), state):
        torch.testing.assert_close(actual, expected)

    start_frames = torch.tensor([98, 99, 105, 106])
    valid = mdp.valid_imagination_start(motion.ref_state(start_frames), MDP.aux(start_frames), 3)
    assert valid.tolist() == [True, False, True, False]


def test_observation_supports_bptt_history(library) -> None:
    _, motion, mdp = library
    frames = torch.tensor([[0, 1, 2], [102, 103, 104]])
    state = motion.ref_state(frames)
    previous_action = torch.zeros(2, 3, 29)
    context = torch.zeros(2, 3, 33)

    obs = mdp.observe(state, previous_action, context, MDP.aux(frames))

    assert obs.shape == (2, 3, 93)
    torch.testing.assert_close(obs[..., 6:35], state[4] - mdp.default_q)


def test_mdp_rejects_batched_default_joint_positions(library) -> None:
    kin, motion, _ = library
    with pytest.raises(ValueError, match="default_q must have shape"):
        MDP(kin, motion, torch.zeros(2, 29), _codec())


def test_mdp_rejects_invalid_goal_frame_count(library) -> None:
    kin, motion, _ = library
    with pytest.raises(ValueError, match="goal_frames must be positive"):
        MDP(kin, motion, torch.zeros(29), _codec(), goal_frames=0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_mdp_to_copies_tensors_without_touching_original(library) -> None:
    kin, motion, mdp = library
    assert mdp.to("cpu") is mdp
    assert motion.to("cpu") is motion
    assert kin.to("cpu") is kin

    moved = mdp.to("mps")

    assert moved is not mdp
    assert moved.default_q.device.type == "mps"
    assert moved.motion.root_p.device.type == "mps"
    assert moved.motion.frame_bin.device.type == "mps"
    assert moved.kin.off_p.device.type == "mps"
    assert mdp.default_q.device.type == "cpu"
    assert mdp.motion.root_p.device.type == "cpu"

    frames = torch.tensor([0, 51, 102, 108], device="mps")
    reference_state = moved.motion.ref_state(frames)
    goal = moved.goal(reference_state, moved.aux(frames))
    assert goal.device.type == "mps"
    cpu_frames = frames.cpu()
    torch.testing.assert_close(
        goal.cpu(),
        mdp.goal(mdp.ref_state(MDP.aux(cpu_frames)), MDP.aux(cpu_frames)),
    )
    state = moved.motion.ref_state(frames)
    zeros = torch.zeros(4, 29, device="mps")
    reward = moved.reward(state, moved.aux(frames), zeros, zeros)
    torch.testing.assert_close(reward.cpu(), torch.full((4,), 0.1), rtol=0, atol=2e-6)


def test_compiled_step_path_follows_a_device_copy(library) -> None:
    """A compiled MDP copied to another device reads the copy's own tensors.

    The compiled wrappers are stored per instance and close over the instance
    they were built from. A copy that kept the original's wrappers would pair
    its own inputs with the original's constants, which torch.compile rejects
    as soon as the two live on different devices.
    """
    kin, motion, _ = library
    mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list()), _codec())
    mdp.compile_step_path(backend="eager")
    frames = torch.tensor([0, 51])
    state = motion.ref_state(frames)
    aux = MDP.aux(frames)
    previous_action = torch.zeros(2, 29)
    context = torch.zeros(2, 33)
    original = mdp.observe(state, previous_action, context, aux)

    moved = mdp._copy_on(torch.device("cpu"))
    moved.default_q = moved.default_q + 0.25

    copied = moved.observe(state, previous_action, context, aux)
    torch.testing.assert_close(copied[:, 6:35], original[:, 6:35] - 0.25, rtol=0, atol=1e-6)
    torch.testing.assert_close(copied[:, :6], original[:, :6], rtol=0, atol=0)
    torch.testing.assert_close(copied[:, 64:93], original[:, 64:93], rtol=0, atol=0)
    torch.testing.assert_close(mdp.observe(state, previous_action, context, aux), original)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_compiled_step_path_copy_runs_on_mps(library) -> None:
    """The learner's MPS copy of a compiled CPU MDP compiles and matches the original."""
    kin, motion, _ = library
    mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list()), _codec())
    mdp.compile_step_path(backend="eager")
    moved = mdp.to("mps")

    frames = torch.tensor([0, 51, 102, 108], device="mps")
    state = moved.motion.ref_state(frames)
    previous_action = torch.full((4, 29), 0.5, device="mps")
    context = torch.full((4, 33), 0.25, device="mps")
    cpu_frames = frames.cpu()
    expected = mdp.observe(
        motion.ref_state(cpu_frames),
        previous_action.cpu(),
        context.cpu(),
        MDP.aux(cpu_frames),
    )
    copied = moved.observe(state, previous_action, context, moved.aux(frames))

    assert copied.device.type == "mps"
    torch.testing.assert_close(copied.cpu(), expected, rtol=1e-5, atol=1e-6)


def test_perfect_tracking_reward_and_termination(library) -> None:
    _, motion, mdp = library
    frames = torch.tensor([0, 51, 102, 108])
    state = motion.ref_state(frames)
    aux = MDP.aux(frames)
    action = torch.zeros(4, 29)
    reward, terms = mdp.reward(state, aux, action, action, terms=True)
    assert MAX_STEP_REWARD == pytest.approx(0.1)
    torch.testing.assert_close(reward, torch.full((4,), 0.1), rtol=0, atol=2e-6)
    torch.testing.assert_close(terms["track"], reward, rtol=0, atol=2e-6)
    torch.testing.assert_close(terms["e_root_pos"], torch.zeros(4))
    assert not mdp.termination(state, aux).any()
    assert (mdp.soft_termination(state, aux) < 1e-4).all()

    rate_reward = mdp.reward(state, aux, torch.ones_like(action), action)
    torch.testing.assert_close(rate_reward, reward - 0.1 * 29 * 0.02, rtol=0, atol=2e-6)

    height_state = tuple(value.clone() for value in state)
    height_state[0][0, 2] += 0.26
    terminated = mdp.termination(height_state, aux)
    assert terminated.tolist() == [True, False, False, False]
    assert mdp.soft_termination(height_state, aux)[0] > 0.5

    tilt_state = tuple(value.clone() for value in state)
    angle = 1.6
    tilt_state[1][1] = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, torch.cos(torch.tensor(angle)), -torch.sin(torch.tensor(angle))],
            [0.0, torch.sin(torch.tensor(angle)), torch.cos(torch.tensor(angle))],
        ]
    )
    assert mdp.termination(tilt_state, aux).tolist() == [False, True, False, False]


def test_dynamic_tracking_rewards(library, monkeypatch: pytest.MonkeyPatch) -> None:
    kin, motion, mdp = library
    frames = torch.tensor([0, 1, 2, 3])
    state = motion.ref_state(frames)
    body_p, body_R, body_v, body_w = (value.clone() for value in kin.forward(*state))
    reference_body = tuple(value.clone() for value in motion.body_state(frames))

    policy_height = torch.tensor(0.5, requires_grad=True)
    body_p[:, [3, 6], 2] = policy_height
    reference_body[0][:, [3, 6], 2] = torch.tensor(
        [[0.7, 1.0], [0.7, 0.79], [0.2, 0.4], [0.2, 0.85]]
    )
    speed_ids = [3, 6, 9, 11]
    body_v.zero_()
    reference_body[2].zero_()
    body_v[:, speed_ids, 0] = torch.tensor([[2.5, 100.0, 2.0, 100.0]] * 2 + [[100.0] * 4] * 2)
    reference_body[2][:, speed_ids, 0] = torch.tensor(
        [[3.0, 1.0, 4.0, 0.0]] * 2 + [[1.9, 1.0, 1.0, 0.0], [2.1, 0.0, 0.0, 0.0]]
    )
    monkeypatch.setattr(kin, "forward", lambda *_: (body_p, body_R, body_v, body_w))
    monkeypatch.setattr(
        motion, "body_state", lambda indices: tuple(value[indices] for value in reference_body)
    )

    action = torch.zeros(4, 29)
    aux = MDP.aux(frames)
    baseline = mdp.reward(state, aux, action, action)
    default_reward = MDP(kin, motion, mdp.default_q, _codec(), RewardCfg()).reward(
        state, aux, action, action
    )
    enabled = MDP(
        kin,
        motion,
        mdp.default_q,
        _codec(),
        RewardCfg(w_amp=1.2, w_speed=0.8),
    )
    reward, terms = enabled.reward(state, aux, action, action, terms=True)

    amp = torch.tensor([0.04, 0.0, 0.0, 0.34])
    speed = torch.tensor([13.0 / 30.0, 13.0 / 30.0, 0.0, 0.0])
    expected_delta = (1.2 * amp + 0.8 * speed) * CONTROL_DT
    torch.testing.assert_close(default_reward, baseline)
    torch.testing.assert_close(reward - baseline, expected_delta)
    torch.testing.assert_close(terms["track"] - baseline, expected_delta)

    (reward[0] - baseline[0]).backward()
    torch.testing.assert_close(policy_height.grad, torch.tensor(1.2 / 0.5 * CONTROL_DT))
