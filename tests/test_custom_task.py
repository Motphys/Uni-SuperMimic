"""A task nothing like motion tracking: its own state codec, its own actor, no goal, no frames.

This is the shape of an in-hand or manipulation task: the state is not a floating
base, the actor is not the goal-conditioned policy, and the MDP needs neither the
previous action nor auxiliary tensors. The learner must train it unchanged.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from tests.fakes import eager_config, make_config, make_learner, make_run
from unisupermimic import MdpBase, SuperMimicLearner, mlp

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
STATE_KEY, TRANSITION_KEY = "supermimic_state", "supermimic"


class PointCodec:
    """A planar point mass: ``state = (position(2), velocity(2))``, ``action = force(2)``."""

    def __init__(self) -> None:
        self.state_dim = 4
        self.feature_dim = 4
        self.increment_dim = 4
        self.action_dim = 2
        self.error_floor = torch.full((4,), 1e-3)

    def flatten(self, state):
        return torch.cat(state, -1)

    def unflatten(self, value):
        return (value[..., :2], value[..., 2:])

    def features(self, state):
        return self.flatten(state)

    def increments(self, state, next_state):
        return torch.cat((next_state[0] - state[0], next_state[1] - state[1]), -1)

    def targets(self, state, next_state):
        return self.increments(state, next_state)

    def integrate(self, state, target, action):
        # The known force enters analytically; the network learns the drift.
        return (state[0] + target[..., :2] + 0.1 * action, state[1] + target[..., 2:])

    def error(self, predicted, target):
        return self.increments(target, predicted)

    def to(self, device):
        moved = PointCodec()
        moved.error_floor = self.error_floor.to(device)
        return moved

    def spec(self) -> dict:
        return {"type": "point_mass"}


class PointMdp(MdpBase):
    context_dim = 1
    obs_dim = 4
    max_step_reward = 1.0
    history_length = 1

    def __init__(self) -> None:
        self.codec = PointCodec()

    def observe(self, state, previous_action, context, aux):
        assert previous_action is None and aux == {}
        return torch.cat(state, -1)

    def add_noise(self, obs):
        return obs

    def reward(self, state, aux, action, previous_action):
        return torch.exp(-state[0].square().sum(-1))

    def soft_termination(self, state, aux):
        return torch.zeros_like(state[0][..., 0])

    def critic_features(self, state, aux, normalized_context):
        return torch.cat((*state, normalized_context), -1)

    def normalize_context(self, context):
        return context

    def to(self, device):
        return self


class PointActor(nn.Module):
    """An MLP on the latest observation; Muon on the trunk's hidden layer."""

    def __init__(self) -> None:
        super().__init__()
        self.net = mlp(4, (16, 16), 2)
        self.normalizer_updates = 0

    @property
    def muon_modules(self) -> tuple[nn.Module, ...]:
        return (self.net,)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor | None) -> torch.Tensor:
        assert goal is None
        return self.net(obs_hist[:, -1])

    def update_normalizers(self, obs: torch.Tensor, goal: torch.Tensor | None) -> None:
        self.normalizer_updates += 1


class PointEnv:
    """A damped point mass with five-step episodes, on the learner's contract."""

    def __init__(self, num_envs: int, device: str = "cpu") -> None:
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.mdp = PointMdp()
        self.s = torch.zeros(num_envs, 4, device=device)
        self.ep_step = torch.zeros(num_envs, dtype=torch.int64, device=device)
        self.state: SimpleNamespace | None = None

    @property
    def supermimic_mdp(self) -> PointMdp:
        return self.mdp

    def _record(self) -> dict:
        return {
            "s": self.s.clone(),
            "xi": torch.ones(self.num_envs, 1, device=self.device),
            "ep_step": self.ep_step.clone(),
        }

    def init_state(self) -> SimpleNamespace:
        self.state = SimpleNamespace(info={STATE_KEY: self._record()})
        return self.state

    def step(self, actions: torch.Tensor) -> SimpleNamespace:
        current = self._record()
        s1 = torch.empty_like(self.s)
        s1[:, :2] = self.s[:, :2] + 0.1 * self.s[:, 2:]
        s1[:, 2:] = 0.9 * self.s[:, 2:] + actions
        self.ep_step = self.ep_step + 1
        done = self.ep_step >= 5
        reward = self.mdp.reward(self.mdp.codec.unflatten(s1), {}, actions, None)
        transition = {
            **current,
            "s1": s1,
            "a": actions.clone(),
            "r": reward,
            "done": done,
            "term": torch.zeros_like(done),
            "ep_len": self.ep_step.float() * done,
            "ep_ret_norm": reward * done,
        }
        self.s = torch.where(done.unsqueeze(-1), torch.zeros_like(s1), s1)
        self.ep_step = torch.where(done, torch.zeros_like(done), self.ep_step)
        self.state = SimpleNamespace(info={STATE_KEY: self._record(), TRANSITION_KEY: transition})
        return self.state


def _config(**overrides):
    values = dict(horizon=2, action_clip=None, lr=1e-3)
    values.update(overrides)
    return make_config(**values)


def test_point_task_trains_with_its_own_codec_and_actor(tmp_path) -> None:
    actor = PointActor()
    learner = make_learner(PointEnv(16), _config(), tmp_path, actor=actor)

    assert learner.actor is actor
    assert learner.buffer.frame_fields == ("s", "xi")
    assert "a_prev" not in learner.buffer.data
    assert learner.wm.codec.spec() == {"type": "point_mass"}
    # Muon follows the actor's declaration: the trunk's hidden layer only.
    assert [id(p) for p in learner.opt_pi.muon_parameters] == [id(actor.net[2].weight)]
    assert learner.obs_hist.shape == (16, 1, 4)

    summary = learner.train(run=make_run(iterations=3, checkpoint_every=100))

    assert summary["completed"] is True and actor.normalizer_updates > 0
    resumed = make_learner(PointEnv(16), _config(), tmp_path / "resumed", actor=PointActor())
    resumed.load(tmp_path / "last.pt")
    for name, value in actor.state_dict().items():
        torch.testing.assert_close(resumed.actor_module.state_dict()[name], value, rtol=0, atol=0)
    # Another task's checkpoint does not load.
    state = learner.state_dict()
    state["task"]["type"] = "floating_base"
    with pytest.raises(ValueError, match="another task contract"):
        resumed.load_state_dict(state)


def test_warmup_world_model_only_iterations_and_a_constant_rate(tmp_path) -> None:
    config = _config(
        warmup_steps=7, wm_only_iterations=2, lr_schedule="constant", normalize_values=False
    )
    actor = PointActor()
    initial = {name: value.clone() for name, value in actor.state_dict().items()}
    reports = []

    class Recorder:
        def start(self, run, **kwargs): ...
        def on_status(self, status): ...
        def on_warmup_done(self): ...
        def on_checkpoint(self, path): ...
        def finish(self): ...
        def close(self): ...

        def on_iteration(self, report):
            reports.append((report, {k: v.clone() for k, v in actor.state_dict().items()}))

    learner = make_learner(PointEnv(16), config, tmp_path, actor=actor)
    learner.train(run=make_run(iterations=4, checkpoint_every=100), sink=Recorder())

    assert [report.policy_updated for report, _ in reports] == [False, False, True, True]
    assert [report.learning_rate for report, _ in reports] == [config.lr] * 4
    # A report is read one iteration late, so the first one already follows two
    # world-model-only iterations: the actor has not moved at all.
    for name, value in reports[0][1].items():
        torch.testing.assert_close(value, initial[name], rtol=0, atol=0)
    # After the policy updates it has.
    assert any(not torch.equal(value, initial[name]) for name, value in reports[-1][1].items())
    # The warm-up filled the buffer before the first update.
    assert learner.buffer.size >= 7 + 4
    # Without value normalization the critic's scale stays neutral.
    assert learner._v_mean.item() == 0.0 and learner._v_std.item() == 1.0
    assert learner._v_init is False
    assert learner.lr_at(10**6) == config.lr  # a constant schedule never decays


def test_action_noise_is_clipped_and_drawn_from_the_global_generator(tmp_path) -> None:
    learners = []
    for noise in (0.0, 0.5):
        actor = PointActor()
        learner = make_learner(
            PointEnv(16),
            _config(action_noise_std=noise, action_clip=0.3),
            tmp_path / str(noise),
            actor=actor,
            seed=3,
        )
        learner.collect(4)
        learners.append(learner)
    quiet, noisy = (learner.buffer.data["a"][:4] for learner in learners)
    assert noisy.abs().max() <= 0.3
    assert not torch.equal(quiet, noisy)
    # Without noise the collected action is the clipped actor output on the pre-step state.
    learner = learners[0]
    pre_step = learner.env.state.info[TRANSITION_KEY]["s"]
    expected = learner.actor(pre_step.unsqueeze(1), None)
    torch.testing.assert_close(quiet[-1], expected.clamp(-0.3, 0.3), rtol=1e-6, atol=1e-6)


@needs_cuda
def test_custom_task_replays_from_cuda_graphs_like_eager(tmp_path) -> None:
    """With every graph on (the default on a CUDA device), the custom codec and actor train
    like the eager path: same metrics, same parameters."""
    # An injected actor is built by the task, so the task seeds its initialization too.
    torch.manual_seed(7)
    eager_actor = PointActor()
    torch.manual_seed(7)
    graph_actor = PointActor()
    eager = make_learner(
        PointEnv(16, "cuda"),
        eager_config(horizon=2),
        tmp_path / "eager",
        device="cuda",
        actor=eager_actor,
    )
    graph = make_learner(
        PointEnv(16, "cuda"),
        _config(horizon=2),
        tmp_path / "graph",
        device="cuda",
        actor=graph_actor,
    )
    assert graph._collect_act_graph is not None and graph._collect_post_graph is not None
    for learner in (eager, graph):
        learner.collect(12)
    assert graph._collect_act_graph.replaying and graph._collect_post_graph.replaying

    def same_draws(update):
        results = []
        for learner in (eager, graph):
            state = torch.cuda.get_rng_state()
            results.append(update(learner))
            torch.cuda.set_rng_state(state)
        return results

    for _ in range(7):  # 3 eager warmups, the capture call, then pure replays
        expected, actual = same_draws(SuperMimicLearner.wm_update)
        for reference, value in zip(expected, actual, strict=True):
            torch.testing.assert_close(value, reference, rtol=1e-4, atol=1e-5)
        expected, actual = same_draws(SuperMimicLearner.policy_update)
        for reference, value in zip(expected, actual, strict=True):
            torch.testing.assert_close(value, reference, rtol=1e-4, atol=1e-5)
        for reference, value in zip(
            eager.actor_module.parameters(), graph.actor_module.parameters(), strict=True
        ):
            torch.testing.assert_close(value, reference, rtol=1e-3, atol=1e-5)
    # The collected trajectories agreed: the buffer and the env are the same.
    for key, reference in eager.buffer.data.items():
        torch.testing.assert_close(
            graph.buffer.data[key][:12], reference[:12], rtol=1e-4, atol=1e-5
        )
