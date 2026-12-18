"""Synthetic SuperVisualMimic MDP and publication-boundary tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from unilab.base.reset_selection import ResetSelection

from unisupermimic.contracts import TRANSITION_KEY
from unisupermimic.contracts.codec import FloatingBaseCodec, FloatingBaseState
from unisupermimic_g1.env import SuperMimicManagerBasedRlEnv
from unisupermimic_g1.manager_terms import SuperMimicCommand
from unisupermimic_g1.mdp import NUM_J
from unisupermimic_g1.robot import G1_JOINT_NAMES, action_scale
from unisupermimic_g1.visual.env import VisualManagerBasedRlEnv
from unisupermimic_g1.visual.manager_terms import VisualCommand, visual_action_target
from unisupermimic_g1.visual.mdp import (
    DEPTH_DIM,
    PACKED_GOAL_DIM,
    SENSOR_HISTORY_LENGTH,
    SENSOR_POSE_DIM,
    TERRAIN_PROBE_DIM,
    VISION_GOAL_DIM,
    UniRayDepthAdapter,
    VisualMDP,
    select_lagged_pose,
)
from unisupermimic_g1.visual.motion import COMMAND_DIM, GOAL_DIM


class _Kin:
    def __init__(self) -> None:
        self.q_lo = -torch.ones(NUM_J)
        self.q_hi = torch.ones(NUM_J)


class _Motion:
    def __init__(self, frames: int = 64) -> None:
        self.calls = 0
        self.command = torch.zeros(frames, COMMAND_DIM)
        self.command[:, 0] = 1.0
        self.command[torch.arange(frames), torch.arange(frames) % COMMAND_DIM] = 1.0
        self.root_p = torch.zeros(frames, 3)
        self.root_p[:, 2] = 0.8
        self.clip_id = torch.zeros(frames, dtype=torch.long)
        self.clip_end = torch.full((frames,), frames - 1, dtype=torch.long)

    def motion_goal(
        self,
        frames: torch.Tensor,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
    ) -> torch.Tensor:
        self.calls += 1
        assert root_pos.shape == (frames.shape[0], 3)
        assert root_quat.shape == (frames.shape[0], 4)
        return frames.float()[:, None].expand(-1, GOAL_DIM)

    def ref_state(self, frames: torch.Tensor) -> FloatingBaseState:
        batch = frames.shape[0]
        rotation = torch.eye(3).expand(batch, 3, 3)
        return (
            self.root_p[frames],
            rotation,
            torch.zeros(batch, 3),
            torch.zeros(batch, 3),
            torch.zeros(batch, NUM_J),
            torch.zeros(batch, NUM_J),
        )


class _Camera:
    def __init__(self) -> None:
        self.calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def __call__(
        self,
        aux_state: torch.Tensor,
        joint_pos: torch.Tensor,
        terrain_ids: torch.Tensor,
        episode_noise: torch.Tensor,
    ) -> torch.Tensor:
        self.calls.append((aux_state.clone(), terrain_ids.clone(), episode_noise.clone()))
        assert joint_pos.shape == (aux_state.shape[0], NUM_J)
        return aux_state[:, :1].expand(-1, DEPTH_DIM)


class _Probe:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(
        self,
        aux_state: torch.Tensor,
        joint_pos: torch.Tensor,
        terrain_ids: torch.Tensor,
    ) -> torch.Tensor:
        self.calls += 1
        assert joint_pos.shape == (aux_state.shape[0], NUM_J)
        return terrain_ids.float()[:, None].expand(-1, TERRAIN_PROBE_DIM)


def _state(batch: int, x: float = 0.0) -> FloatingBaseState:
    position = torch.zeros(batch, 3)
    position[:, 0] = x
    position[:, 2] = 0.8
    return (
        position,
        torch.eye(3).expand(batch, 3, 3),
        torch.zeros(batch, 3),
        torch.zeros(batch, 3),
        torch.arange(batch * NUM_J, dtype=torch.float32).reshape(batch, NUM_J) / 100,
        torch.zeros(batch, NUM_J),
    )


def _aux(frames: torch.Tensor) -> dict[str, torch.Tensor]:
    batch = frames.shape[0]
    history = torch.zeros(batch, 5, 36)
    history[..., 0] = torch.arange(5).view(1, 5)
    history[..., 3] = 1.0
    history[..., 0] += torch.arange(batch).view(batch, 1) * 10
    return VisualMDP.visual_aux(
        frames,
        torch.arange(batch, dtype=torch.long) + 4,
        history,
        torch.full((batch, 7), 0.25),
    )


def _mdp(batch: int = 4) -> tuple[VisualMDP, _Camera]:
    camera = _Camera()
    mdp = VisualMDP(
        _Kin(),  # type: ignore[arg-type]
        _Motion(),  # type: ignore[arg-type]
        torch.zeros(NUM_J),
        FloatingBaseCodec(NUM_J),
        camera=camera,
        terrain_probe=_Probe(),
    )
    assert mdp.goal_dim == PACKED_GOAL_DIM
    assert mdp.aux_schema["sensor_pose"].shape == (5, 36)
    assert mdp.aux_schema["camera_noise"].shape == (7,)
    return mdp, camera


def test_advance_aux_appends_landing_pose_and_keeps_episode_fields() -> None:
    mdp, _ = _mdp()
    aux = _aux(torch.tensor([3, 8]))
    landing = _state(2, x=99.0)
    advanced = mdp.advance_aux(aux, next_state=landing, action=torch.zeros(2, NUM_J))

    assert advanced["f"].tolist() == [4, 9]
    assert torch.equal(advanced["terrain_id"], aux["terrain_id"])
    assert torch.equal(advanced["camera_noise"], aux["camera_noise"])
    assert advanced["sensor_pose"].shape == (2, 5, 36)
    assert torch.equal(advanced["sensor_pose"][:, :-1], aux["sensor_pose"][:, 1:])
    assert advanced["sensor_pose"][:, -1, 0].tolist() == [99.0, 99.0]
    assert advanced["sensor_pose"][:, -1, 3].tolist() == [1.0, 1.0]
    assert torch.equal(advanced["sensor_pose"][:, -1, 7:], landing[4])


def test_lagged_selection_and_packed_goal_only_render_vision_half() -> None:
    torch.manual_seed(4)
    mdp, camera = _mdp()
    frames = torch.tensor([5, 6, 7, 8])
    aux = _aux(frames)
    state = _state(4)
    goal = mdp.goal(state, aux)

    assert goal.shape == (4, PACKED_GOAL_DIM)
    assert torch.equal(goal[:, :GOAL_DIM], frames.float()[:, None].expand(-1, GOAL_DIM))
    assert torch.count_nonzero(goal[:2, GOAL_DIM:]) == 0
    assert goal[2:, GOAL_DIM:].shape == (2, VISION_GOAL_DIM)
    assert len(camera.calls) == 1
    seen, terrain, noise = camera.calls[0]
    assert seen.shape == (2, 7)
    assert terrain.tolist() == [6, 7]
    assert noise.shape == (2, 7)
    for row, depth in enumerate(goal[2:, GOAL_DIM : GOAL_DIM + DEPTH_DIM], start=2):
        expected = {float(aux["sensor_pose"][row, 0, 0]), float(aux["sensor_pose"][row, 1, 0])}
        assert float(depth[0]) in expected
        assert torch.all(depth == depth[0])
    assert torch.equal(goal[2:, GOAL_DIM + DEPTH_DIM :], mdp.motion.command[frames[2:]])

    selected = select_lagged_pose(aux["sensor_pose"], torch.tensor([0, 3, 4, 1]))
    assert selected[:, 0].tolist() == [4.0, 11.0, 20.0, 33.0]


def test_wm_and_critic_append_probes_and_motion_goal() -> None:
    mdp, _ = _mdp()
    aux = _aux(torch.tensor([0, 1, 2, 3]))
    state = _state(4)
    action = torch.zeros(4, NUM_J)
    context = torch.ones(4, 33)

    wm = mdp.wm_features(state, action, context, aux)
    critic = mdp.critic_features(state, aux, context)
    assert wm.shape == (4, mdp.codec.feature_dim + NUM_J + 33 + TERRAIN_PROBE_DIM)
    assert critic.shape == (4, 71 + GOAL_DIM + 33 + TERRAIN_PROBE_DIM)
    assert torch.equal(
        wm[:, -TERRAIN_PROBE_DIM:], aux["terrain_id"].float()[:, None].expand(-1, 192)
    )
    assert torch.equal(critic[:, -TERRAIN_PROBE_DIM:], wm[:, -TERRAIN_PROBE_DIM:])
    assert torch.equal(critic[:, 71 : 71 + GOAL_DIM], mdp._motion_goal(state, aux["f"]))


def test_normalizer_inputs_skip_probes_and_imagination_reuses_motion_goal() -> None:
    mdp, _ = _mdp()
    state = _state(4)
    aux = _aux(torch.tensor([0, 1, 2, 3]))
    context = torch.ones(4, 33)
    action = torch.zeros(4, NUM_J)

    normalizer = mdp.wm_normalizer_features(state, action, context, aux)
    assert normalizer.shape == (4, mdp.codec.feature_dim + NUM_J)
    assert mdp.terrain_probe.calls == 0

    mdp.goal(state, aux)
    cached = aux["_motion_goal"]
    mdp.wm_features(state, action, context, aux)
    mdp.critic_features(state, aux, context)
    assert mdp.motion.calls == 1
    torch.testing.assert_close(mdp.last_critic_features[:, 71 : 71 + GOAL_DIM], cached)


def test_real_observation_bias_supports_batched_replay_history() -> None:
    mdp, _ = _mdp()
    state = _state(2)
    history_state = tuple(
        value.unsqueeze(1).expand(-1, 10, *([-1] * (value.ndim - 1))) for value in state
    )
    context = torch.zeros(2, 10, 33)
    context[..., 1:30] = 0.01
    aux = {
        name: value.unsqueeze(1).expand(-1, 10, *([-1] * (value.ndim - 1)))
        for name, value in _aux(torch.tensor([1, 2])).items()
    }

    previous = torch.zeros(2, 10, NUM_J)
    observed = mdp.real_observation(history_state, previous, context, aux)

    expected = mdp.observe(history_state, previous, context, aux).clone()
    expected[..., 6:35] += 0.01
    torch.testing.assert_close(observed, expected)


def test_wm_window_recomputes_its_own_motion_goal_after_actor_goal() -> None:
    mdp, _ = _mdp()
    mdp.goal(_state(4), _aux(torch.tensor([10, 11, 12, 13])))
    state = _state(2)
    aux = _aux(torch.tensor([20, 21]))
    context = torch.ones(2, 33)

    mdp.wm_features(state, torch.zeros(2, NUM_J), context, aux)

    expected = mdp._motion_goal(state, aux["f"])
    torch.testing.assert_close(mdp.last_critic_features[:, 71 : 71 + GOAL_DIM], expected)


def test_uniray_adapter_uses_inference_tensor_identity_without_version_counter() -> None:
    class Camera:
        def __init__(self) -> None:
            self.updates = []

        def __call__(self, body_pos, body_quat, boxes, noise, *, update_geometry):
            self.updates.append(update_geometry)
            return torch.zeros(boxes.shape[0], DEPTH_DIM)

    adapter = object.__new__(UniRayDepthAdapter)
    camera = Camera()
    adapter._cameras = {2: camera}
    adapter._terrain_versions = {}
    adapter.motion = SimpleNamespace(terrain_table=torch.zeros(4, 1, 10))
    adapter.body_pose = lambda state, joints: (state, joints)
    with torch.inference_mode():
        terrain = torch.tensor([0, 1])
        adapter(torch.zeros(2, 7), torch.zeros(2, NUM_J), terrain, torch.zeros(2, 7))
        adapter(torch.zeros(2, 7), torch.zeros(2, NUM_J), terrain, torch.zeros(2, 7))
        terrain = torch.tensor([0, 1])
        adapter(torch.zeros(2, 7), torch.zeros(2, NUM_J), terrain, torch.zeros(2, 7))

    assert camera.updates == [True, False, True]


def test_termination_adds_strict_three_dimensional_distance() -> None:
    mdp, _ = _mdp(batch=3)
    aux = _aux(torch.tensor([0, 0, 0]))
    state = _state(3)
    state[0][1, 0] = 1.0
    state[0][2, 0] = 1.01
    assert mdp.termination(state, aux).tolist() == [False, False, True]


def _publication_command() -> SimpleNamespace:
    batch = 2
    live_state = (
        torch.full((batch, 3), 10.0),
        torch.eye(3).expand(batch, 3, 3),
        torch.full((batch, 3), 10.0),
        torch.full((batch, 3), 10.0),
        torch.full((batch, NUM_J), 10.0),
        torch.full((batch, NUM_J), 10.0),
    )
    reset_state = tuple(torch.full_like(value, 20.0) for value in live_state)
    live_aux = _aux(torch.tensor([11, 12]))
    reset_aux = _aux(torch.tensor([1, 2]))
    reset_aux["terrain_id"] = torch.tensor([40, 41])
    for value in reset_aux.values():
        if value.dtype.is_floating_point:
            value.fill_(20.0)
    return SimpleNamespace(
        f=live_aux["f"],
        xi=torch.zeros(batch, 33),
        a_prev=torch.zeros(batch, NUM_J),
        ep_step=torch.tensor([0, 7]),
        reset_state_carrier=reset_state,
        _live_state_carrier=live_state,
        reset_aux_carrier=reset_aux,
        live_aux_carrier=live_aux,
        state=lambda: live_state,
        aux=lambda: live_aux,
    )


def test_current_info_merges_post_reset_rows_through_fixed_addresses() -> None:
    command = _publication_command()
    env = VisualManagerBasedRlEnv.__new__(VisualManagerBasedRlEnv)
    env._supermimic_command = command
    env._visual_command = command
    reset_mask = torch.tensor([True, False])

    current = env._current_info_into(None, reset_mask)
    assert current["f"].tolist() == [1, 12]
    assert current["terrain_id"].tolist() == [40, 5]
    assert current["s"][0, 0].item() == 20.0
    assert current["s"][1, 0].item() == 10.0
    assert current["sensor_pose"][0, 0, 0].item() == 20.0
    assert current["sensor_pose"][1, -1, 0].item() == 14.0

    target = {name: torch.zeros_like(value) for name, value in current.items()}
    addresses = {name: value.data_ptr() for name, value in target.items()}
    env._current_info_into(target, reset_mask)
    command.reset_aux_carrier["f"][0] = 99
    env._current_info_into(target, reset_mask)
    assert target["f"].tolist() == [99, 12]
    assert {name: value.data_ptr() for name, value in target.items()} == addresses


def test_transition_keeps_pre_action_aux_across_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    pre_aux = _aux(torch.tensor([30, 31]))
    post_reset = _aux(torch.tensor([0, 0]))
    post_reset["sensor_pose"].zero_()
    updated = SimpleNamespace(info={TRANSITION_KEY: {"f": pre_aux["f"]}})

    def base_update(self: object, state: object) -> SimpleNamespace:
        del self, state
        return updated

    monkeypatch.setattr(SuperMimicManagerBasedRlEnv, "_update_state_in_read_phase", base_update)
    env = VisualManagerBasedRlEnv.__new__(VisualManagerBasedRlEnv)
    env._visual_pre_aux = {name: value.clone() for name, value in pre_aux.items()}
    result = env._update_state_in_read_phase(object())  # type: ignore[arg-type]
    transition = result.info[TRANSITION_KEY]
    assert transition["f"].tolist() == [30, 31]
    assert transition["terrain_id"].tolist() == [4, 5]
    assert torch.equal(transition["sensor_pose"], pre_aux["sensor_pose"])
    assert not torch.equal(transition["sensor_pose"], post_reset["sensor_pose"])
    assert env._visual_pre_aux is None


class _BoxEntity:
    def __init__(self) -> None:
        self.sizes: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.poses: list[tuple[object, torch.Tensor]] = []

    def write_geom_size_to_sim(
        self, values: torch.Tensor, *, env_ids: torch.Tensor, term_name: str
    ) -> None:
        assert term_name == "supervisualmimic_boxes"
        self.sizes.append((values.clone(), env_ids.clone()))

    def write_mocap_pose_to_sim(
        self, poses: object, *, env_ids: torch.Tensor, term_name: str
    ) -> None:
        assert term_name == "supervisualmimic_boxes"
        self.poses.append((poses, env_ids.clone()))


class _ResetRng:
    def random(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.zeros(shape)

    def uniform(self, lower: float, upper: float, shape: tuple[int, ...]) -> torch.Tensor:
        assert (lower, upper) == (-1.0, 1.0)
        return torch.full(shape, 0.5)


def test_reset_syncs_sixteen_public_box_entities_and_visual_aux() -> None:
    boxes = torch.zeros(4, 16, 10)
    boxes[..., 3] = 1.0
    boxes[..., 7:10] = 2.0
    boxes[..., 0] = torch.arange(4)[:, None] + torch.arange(16)[None, :] / 100
    motion = SimpleNamespace(
        clip_id=torch.tensor([2, 3]),
        terrain_table=boxes,
        terrain_ids=lambda clips, variants: clips + variants,
    )
    command = VisualCommand.__new__(VisualCommand)
    command._env = SimpleNamespace(num_envs=2)
    command._device = torch.device("cpu")
    command.motion = motion
    command.f = torch.tensor([0, 1])
    command._variants = torch.tensor([0])
    command._rng = _ResetRng()
    command._env_origins = torch.tensor([[0.0, 0.0, 0.0], [100.0, 200.0, 300.0]])
    command._box_entities = [_BoxEntity() for _ in range(16)]
    command.terrain_id = torch.zeros(2, dtype=torch.long)
    command.sensor_pose = torch.zeros(2, 5, 36)
    command.camera_noise = torch.zeros(2, 7)
    command._reset_state_carrier = _state(2, x=7.0)
    command._reset_aux_carrier = {name: value.clone() for name, value in command.aux().items()}

    command._reset_visual_rows(torch.tensor([1]))

    assert command.terrain_id.tolist() == [0, 3]
    for slot, entity in enumerate(command._box_entities):
        assert len(entity.sizes) == len(entity.poses) == 1
        size, ids = entity.sizes[0]
        assert ids.tolist() == [1]
        assert torch.equal(size, boxes[3, slot, 7:10].unsqueeze(0).unsqueeze(0) * 0.5)
        poses, _ = entity.poses[0]
        assert isinstance(poses, torch.Tensor)
        expected = boxes[3, slot, :7].clone()
        expected[:3] += torch.tensor([100.0, 200.0, 300.0])
        assert torch.allclose(torch.as_tensor(poses)[0], expected)
    assert command.sensor_pose[1, :, 0].tolist() == [7.0] * 5
    assert command.sensor_pose[1, :, 3].tolist() == [1.0] * 5
    assert torch.count_nonzero(command.sensor_pose[0]) == 0
    assert command.camera_noise[1].tolist() == [0.5] * 7
    assert command._reset_aux_carrier["terrain_id"].tolist() == [0, 3]


def test_fixed_shape_reset_fails_closed_before_touching_command_state() -> None:
    command = VisualCommand.__new__(VisualCommand)
    selection = ResetSelection.allocate(2, "cpu")
    with pytest.raises(RuntimeError, match="public Entity API"):
        command.reset(selection)


def test_real_bias_imagination_and_wm_action_have_distinct_reference_semantics() -> None:
    mdp, _ = _mdp(batch=2)
    default_q = torch.linspace(-0.4, 0.5, NUM_J)
    mdp.default_q = default_q
    scale = torch.tensor([action_scale(name) for name in G1_JOINT_NAMES])
    torch.testing.assert_close(mdp.action_scale, scale)

    state = _state(2)
    previous_action = torch.full((2, NUM_J), 0.25)
    action = torch.tensor([[-1.0] * NUM_J, [0.5] * NUM_J])
    context = torch.zeros(2, 33)
    context[:, 1:30] = torch.linspace(-0.01, 0.01, NUM_J)
    aux = _aux(torch.tensor([0, 1]))

    real = mdp.real_observation(state, previous_action, context, aux)
    imagined = mdp.observe(state, previous_action, context, aux)
    torch.testing.assert_close(real[:, 6 : 6 + NUM_J], state[4] + context[:, 1:30] - default_q)
    torch.testing.assert_close(imagined[:, 6 : 6 + NUM_J], state[4] - default_q)
    torch.testing.assert_close(
        visual_action_target(default_q, context[:, 1:30], scale, action),
        default_q + scale * action - context[:, 1:30],
    )

    features = mdp.wm_features(state, action, context, aux)
    action_slice = slice(mdp.codec.feature_dim, mdp.codec.feature_dim + NUM_J)
    torch.testing.assert_close(features[:, action_slice], default_q + scale * action)


def test_visual_context_uses_the_reference_com_axis_scales() -> None:
    mdp, _ = _mdp(batch=1)
    context = torch.zeros(1, 33)
    context[0, 0] = 1.2
    context[0, 1:30] = 0.01
    context[0, 30:33] = torch.tensor([0.025, 0.05, -0.05])
    normalized = mdp.normalize_context(context)
    torch.testing.assert_close(normalized[0, :1], torch.ones(1))
    torch.testing.assert_close(normalized[0, 1:30], torch.ones(NUM_J))
    torch.testing.assert_close(normalized[0, 30:33], torch.tensor([1.0, 1.0, -1.0]))


def test_imagination_allows_clip_tails_and_holds_the_inclusive_clip_end() -> None:
    mdp, _ = _mdp(batch=2)
    aux = _aux(torch.tensor([62, 63]))
    landing = _state(2)
    action = torch.zeros(2, NUM_J)

    assert mdp.valid_imagination_start(landing, aux, horizon=32).all()
    advanced = mdp.advance_aux(aux, next_state=landing, action=action)
    assert advanced["f"].tolist() == [63, 63]
    repeated = mdp.advance_aux(advanced, next_state=landing, action=action)
    assert repeated["f"].tolist() == [63, 63]


def test_command_update_clamps_to_pre_increment_clip_at_library_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    command = VisualCommand.__new__(VisualCommand)
    command.eval_mode = True
    command.f = torch.tensor([3, 7])
    command.motion = SimpleNamespace(
        clip_id=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]),
        clip_end=torch.tensor([3, 7]),
    )
    state = _state(2, x=9.0)
    command.state = lambda: state
    command.sensor_pose = torch.zeros(2, SENSOR_HISTORY_LENGTH, SENSOR_POSE_DIM)
    monkeypatch.setattr(SuperMimicCommand, "_update_command", lambda self: self.f.add_(1))

    command._update_command()

    assert command.f.tolist() == [3, 7]
    assert command.sensor_pose[:, -1, 0].tolist() == [9.0, 9.0]


def test_soft_termination_is_sigmoid_of_the_largest_normalized_error() -> None:
    mdp, _ = _mdp(batch=1)
    state = _state(1)
    state[0][0, 2] -= 0.9 * mdp.cfg.term_height
    state[1][0, 2, 2] -= 0.5 * mdp.cfg.term_tilt
    probability = mdp.soft_termination(state, _aux(torch.tensor([0])))
    torch.testing.assert_close(probability, torch.tensor([torch.sigmoid(torch.tensor(-2.0))]))


@pytest.mark.parametrize("kind", ["height", "tilt", "far"])
def test_soft_termination_threshold_is_half_with_finite_gradient(kind: str) -> None:
    mdp, _ = _mdp(batch=1)
    state = _state(1)
    position = state[0].clone()
    rotation = state[1].clone()
    if kind == "height":
        position[0, 2] -= mdp.cfg.term_height
    elif kind == "tilt":
        rotation[0, 2, 2] -= mdp.cfg.term_tilt
    else:
        position[0, 0] = 1.0
    position.requires_grad_(True)
    rotation.requires_grad_(True)
    differentiated = (position, rotation, *state[2:])

    probability = mdp.soft_termination(differentiated, _aux(torch.tensor([0])))
    torch.testing.assert_close(probability, torch.tensor([0.5]))
    probability.sum().backward()
    gradient = position.grad if kind in {"height", "far"} else rotation.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0.0


def test_visual_reset_rewrites_joint_positions_at_soft_limits() -> None:
    command = VisualCommand.__new__(VisualCommand)
    position = torch.linspace(-2.0, 2.0, NUM_J).unsqueeze(0)
    velocity = torch.ones(1, NUM_J)
    command._reset_state_carrier = (
        torch.zeros(1, 3),
        torch.eye(3).unsqueeze(0),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        position,
        velocity,
    )
    command.mdp = SimpleNamespace(
        soft_lo=torch.full((NUM_J,), -0.5), soft_hi=torch.full((NUM_J,), 0.5)
    )
    writes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    command.robot = SimpleNamespace(
        write_joint_state_to_sim=lambda p, v, env_ids: writes.append(
            (p.clone(), v.clone(), env_ids.clone())
        )
    )
    clamped = command.clamp_reset_joints(position)

    expected = position.clamp(-0.5, 0.5)
    torch.testing.assert_close(clamped, expected)
    assert not writes
