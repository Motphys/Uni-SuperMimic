from types import SimpleNamespace

import pytest
import torch

from unisupermimic_g1.visual.codec import GenCoordCodec
from unisupermimic_g1.visual.mdp import VisualParkourMdp


class DummyDepth:
    num_pixels = 58 * 87
    config = SimpleNamespace(height=58, width=87)

    def process(self, raw_distance, noise):
        del noise
        return torch.zeros_like(raw_distance)

    def process_suffix(self, raw_distance, noise, *, start):
        del noise
        self.last_suffix = (raw_distance.shape[0], start)
        return torch.zeros_like(raw_distance)


class SelectedDepth(DummyDepth):
    def process(self, raw_distance, noise):
        del noise
        return raw_distance

    def process_suffix(self, raw_distance, noise, *, start):
        del noise
        self.last_suffix = (raw_distance.shape[0], start)
        return raw_distance


class ExternalRayRenderer:
    def __init__(self):
        self.calls = []
        self.call_options = []

    def __call__(
        self,
        state,
        terrain_ids,
        *,
        env_ids=None,
        env_start=None,
        camera_noise=None,
        copy_result=True,
    ):
        self.calls.append((state, terrain_ids, env_ids))
        self.call_options.append(
            {
                "env_start": env_start,
                "camera_noise_shape": None if camera_noise is None else tuple(camera_noise.shape),
                "copy_result": copy_result,
            }
        )
        return torch.ones(state[0].shape[0], 58 * 87, device=terrain_ids.device)


class ContiguousExternalRayRenderer(ExternalRayRenderer):
    supports_contiguous_env_start = True


class CountingProbe:
    def __init__(self):
        self.calls = 0

    def __call__(self, aux, joints, terrain):
        self.calls += 1
        return torch.cat((aux[:, :3], joints[:, :2], terrain[:, None].float()), -1)


class DummyMotion:
    def __init__(self, frames=64):
        self.num_frames = frames
        self.clip_id = torch.zeros(frames, dtype=torch.long)
        self.clip_end = torch.tensor([frames - 1])

    def ref_state(self, frames):
        value = frames.to(torch.float32)
        position = torch.stack((value, torch.zeros_like(value), torch.zeros_like(value)), -1)
        rotation = torch.eye(3).expand(*frames.shape, 3, 3).clone()
        linear = torch.zeros(*frames.shape, 3)
        angular = torch.zeros(*frames.shape, 3)
        joint_pos = value.unsqueeze(-1).expand(*frames.shape, 29)
        joint_vel = -joint_pos
        return position, rotation, linear, angular, joint_pos, joint_vel


class DummyTrackingMdp:
    context_dim = 33
    max_step_reward = 1.0

    def __init__(self):
        self.motion = DummyMotion()
        self.cfg = SimpleNamespace(term_height=0.25, term_tilt=0.8)

    def normalize_context(self, context):
        return torch.cat(
            (
                (context[..., :1] - 0.75) / 0.45,
                context[..., 1:30] / 0.01,
                context[..., 30:33] / 0.05,
            ),
            -1,
        )

    def reward(self, state, aux, action, previous_action):
        return torch.zeros(state[0].shape[0])

    def add_noise(self, obs):
        return obs + 1.0

    def to(self, device):
        return self


def _state(batch=2):
    return (
        torch.zeros(batch, 3),
        torch.eye(3).expand(batch, -1, -1).clone(),
        torch.zeros(batch, 3),
        torch.zeros(batch, 3),
        torch.zeros(batch, 29),
        torch.zeros(batch, 29),
    )


def _aux(batch=2, frame=0):
    return {
        "f": torch.full((batch,), frame, dtype=torch.long),
        "terrain_id": torch.zeros(batch, dtype=torch.long),
        "camera_noise": torch.zeros(batch, 7),
        "sensor_aux": torch.zeros(batch, 7),
        "sensor_joint": torch.zeros(batch, 29),
        "sensor_aux_history": torch.zeros(batch, 5, 7),
        "sensor_joint_history": torch.zeros(batch, 5, 29),
        "ray_distance": torch.zeros(batch, 58 * 87),
    }


def _mdp(
    tracking=True,
    default_joint_pos=None,
    action_scale=None,
    depth=None,
    terrain_probe=None,
    ray_renderer=None,
    motion_share=0.5,
):
    return VisualParkourMdp(
        GenCoordCodec(29, torch.zeros(29)),
        torch.zeros(64, 15),
        DummyDepth() if depth is None else depth,
        terrain_probe=terrain_probe,
        default_joint_pos=default_joint_pos,
        tracking_mdp=DummyTrackingMdp() if tracking else None,
        action_scale=torch.ones(29) if action_scale is None else action_scale,
        motion_share=motion_share,
        ray_renderer=ray_renderer,
    )


def test_visual_mdp_contract_and_imagined_aux():
    mdp = _mdp(tracking=False)
    assert mdp.obs_dim == 93
    assert mdp.context_dim == 33
    assert mdp.goal_dim == 5731
    assert "ray_distance" not in mdp.aux_schema
    state = _state()
    aux = _aux()
    assert mdp.goal(state, aux).shape == (2, 5731)
    next_aux = mdp.advance_aux(aux, next_state=state, action=torch.zeros(2, 29))
    assert next_aux["f"].tolist() == [1, 1]


def test_visual_mdp_delegates_proprio_noise_to_tracking_mdp():
    mdp = _mdp()
    assert torch.equal(mdp.add_noise(torch.zeros(2, 93)), torch.ones(2, 93))


def test_goal_rejects_missing_real_ray_scan_without_external_renderer():
    mdp = _mdp(tracking=False, motion_share=0.0)
    aux = _aux(1)
    del aux["ray_distance"]
    with pytest.raises(RuntimeError, match="external RayCamera renderer"):
        mdp.goal(_state(1), aux)


def test_goal_keeps_legacy_renderer_fallback(monkeypatch):
    renderer = ExternalRayRenderer()
    mdp = _mdp(tracking=False, ray_renderer=renderer, motion_share=0.5)
    aux = _aux(4)
    del aux["ray_distance"]
    for row in range(4):
        aux["sensor_aux_history"][row, :, 0] = torch.arange(5) + 100 * row
        aux["sensor_aux_history"][row, :, 3] = 1.0
        aux["sensor_joint_history"][row, :, 0] = torch.arange(5) + 100 * row
    lag = torch.tensor([3, 4])
    monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: lag)
    goal = mdp.goal(_state(4), aux)
    assert goal.shape == (4, 5731)
    assert len(renderer.calls) == 1
    seen, terrain, env_ids = renderer.calls[0]
    assert env_ids.tolist() == [2, 3]
    assert terrain.tolist() == [0, 0]
    assert seen[0][:, 0].tolist() == [201.0, 300.0]
    assert seen[4][:, 0].tolist() == [201.0, 300.0]
    assert renderer.call_options == [
        {"env_start": None, "camera_noise_shape": None, "copy_result": True}
    ]


def test_goal_passes_contiguous_suffix_contract_to_capable_renderer(monkeypatch):
    renderer = ContiguousExternalRayRenderer()
    mdp = _mdp(tracking=False, ray_renderer=renderer, motion_share=0.5)
    aux = _aux(4)
    del aux["ray_distance"]
    monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: torch.tensor([3, 4]))
    mdp.goal(_state(4), aux)
    assert renderer.call_options == [
        {"env_start": 2, "camera_noise_shape": (2, 7), "copy_result": False}
    ]


def test_goal_routes_only_contiguous_vision_slots():
    depth = SelectedDepth()
    mdp = _mdp(tracking=False, depth=depth)
    aux = _aux(6)
    aux["ray_distance"][:, 0] = torch.arange(6)
    goal = mdp.goal(_state(6), aux)
    vision = goal[:, 670 : 670 + depth.num_pixels]

    torch.testing.assert_close(vision[:3], torch.zeros_like(vision[:3]))
    torch.testing.assert_close(vision[3:, 0], torch.tensor([3.0, 4.0, 5.0]))
    assert depth.last_suffix == (3, 3)


def test_reference_goal_uses_stride_five_and_clamps_to_clip():
    mdp = _mdp()
    state = _state(1)
    goal = mdp.goal(state, _aux(1, frame=0))[:, :670].reshape(1, 10, 67)
    torch.testing.assert_close(goal[0, :, 0], torch.arange(10, dtype=torch.float32) * 5)

    clipped = mdp.goal(state, _aux(1, frame=60))[:, :670].reshape(1, 10, 67)
    torch.testing.assert_close(clipped[0, :, 0], torch.tensor([60.0] + [63.0] * 9))

    root_frame_state = list(_state(1))
    root_frame_state[1] = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    root_frame_goal = mdp.goal(tuple(root_frame_state), _aux(1, frame=1))[:, :670].reshape(
        1, 10, 67
    )
    torch.testing.assert_close(root_frame_goal[0, 0, 58:61], torch.tensor([0.0, -1.0, 0.0]))


def test_wm_features_use_proc_action_and_keep_context():
    default = torch.arange(29, dtype=torch.float32) * 0.1
    scale = torch.full((29,), 2.0)
    mdp = _mdp(default_joint_pos=default, action_scale=scale)
    state = _state(1)
    action = torch.full((1, 29), 0.5)
    context_a = torch.zeros(1, 33)
    context_b = context_a.clone()
    context_b[:, 1] = 2.0
    feature_a = mdp.wm_features(state, action, context_a, _aux(1))
    feature_b = mdp.wm_features(state, action, context_b, _aux(1))
    assert feature_a.shape == (1, 130)
    torch.testing.assert_close(feature_a[:, 68:97], (default + scale * action).reshape(1, -1))
    torch.testing.assert_close(feature_b[0, 68] - feature_a[0, 68], torch.tensor(0.02))
    assert not torch.equal(feature_a, feature_b)
    torch.testing.assert_close(feature_b[:, -33:], context_b)


def test_wm_skips_critic_cache_production_when_reuse_is_inactive(monkeypatch):
    mdp = _mdp()
    mdp._publish_critic_features = False
    monkeypatch.setattr(
        mdp,
        "_reference_goal",
        lambda *args: (_ for _ in ()).throw(AssertionError("critic goal should not run")),
    )
    features = mdp.wm_features(_state(1), torch.zeros(1, 29), torch.zeros(1, 33), _aux(1))
    assert features.shape == (1, 130)
    assert mdp._last_critic_features is None


def test_wm_publishes_identical_critic_features_without_repeating_probe():
    probe = CountingProbe()
    mdp = _mdp(terrain_probe=probe)
    state, aux = _state(2), _aux(2)
    context = torch.zeros(2, 33)

    mdp.wm_features(state, torch.zeros(2, 29), context, aux)
    cached = mdp.last_critic_features
    assert probe.calls == 1
    direct = mdp.critic_features(state, aux, context)

    torch.testing.assert_close(cached, direct, rtol=0.0, atol=0.0)
    assert probe.calls == 2


def test_critic_changes_with_reference_frame():
    mdp = _mdp()
    state = _state(1)
    context = torch.zeros(1, 33)
    first = mdp.critic_features(state, _aux(1, frame=0), context)
    second = mdp.critic_features(state, _aux(1, frame=1), context)
    assert first.shape == (1, 771)
    assert not torch.equal(first, second)


def test_far_threshold_has_half_soft_termination_probability():
    mdp = _mdp()
    state = list(_state(1))
    state[0] = torch.tensor([[1.0, 0.0, 0.0]])
    probability = mdp.soft_termination(tuple(state), _aux(1, frame=0))
    torch.testing.assert_close(probability, torch.tensor([0.5]))
    assert not mdp.termination(tuple(state), _aux(1, frame=0)).item()


def test_valid_imagination_respects_clip_boundary():
    mdp = _mdp()
    state = _state(2)
    aux = _aux(2)
    aux["f"] = torch.tensor([53, 54])
    assert mdp.valid_imagination_start(state, aux, horizon=10).tolist() == [True, False]
