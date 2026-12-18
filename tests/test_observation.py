"""Observation histories and the inference actor."""

from __future__ import annotations

import pytest
import torch

from tests.fakes import STATE_KEY, FakeEnv, FakeMdp, LinearActor
from unisupermimic import ActorRunner, ObservationHistory, Policy
from unisupermimic.inference import current_record

HIST, OBS_DIM, GOAL_DIM = 2, 6, 6


def _frame(*values: float) -> torch.Tensor:
    return torch.tensor([[value] for value in values])


def test_history_pushes_oldest_first_and_restarts_fresh_rows() -> None:
    history = ObservationHistory(num_envs=2, length=3, obs_dim=1, device="cpu")
    values = history.push_(_frame(1.0, 10.0), fresh=torch.tensor([True, False]))
    assert values.tolist() == [[[1.0], [1.0], [1.0]], [[0.0], [0.0], [10.0]]]
    history.push_(_frame(2.0, 20.0))
    assert history.values.tolist() == [[[1.0], [1.0], [2.0]], [[0.0], [10.0], [20.0]]]
    history.push_(_frame(3.0, 30.0), fresh=torch.tensor([False, True]))
    assert history.values.tolist() == [[[1.0], [2.0], [3.0]], [[30.0], [30.0], [30.0]]]
    # The buffer is rewritten in place, as a captured graph needs.
    assert values.data_ptr() == history.values.data_ptr()


def test_functional_push_matches_the_in_place_one() -> None:
    in_place = ObservationHistory(2, 3, 1, "cpu")
    functional = ObservationHistory(2, 3, 1, "cpu")
    fresh = torch.tensor([True, False])
    in_place.push_(_frame(1.0, 10.0), fresh=fresh)
    functional.fill_(_frame(1.0, 10.0))
    functional.values[1] = _frame(0.0).expand(3, 1)  # a non-fresh row starts from zeros
    for value in (2.0, 3.0, 4.0):
        in_place.push_(_frame(value, value * 10))
        functional.push(_frame(value, value * 10))
    torch.testing.assert_close(functional.values, in_place.values, rtol=0, atol=0)


def test_history_fill_and_set_rows() -> None:
    history = ObservationHistory(3, 2, 2, "cpu")
    history.fill_(torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    assert history.values[0].tolist() == [[1.0, 2.0]] * 2
    history.set_rows_(torch.tensor([2]), torch.tensor([[7.0, 8.0]]))
    assert history.values[2].tolist() == [[7.0, 8.0]] * 2
    assert history.values[1].tolist() == [[3.0, 4.0]] * 2
    with pytest.raises(ValueError, match="length must be positive"):
        ObservationHistory(1, 0, 1, "cpu")


def _policy() -> Policy:
    torch.manual_seed(0)
    return Policy(
        obs_dim=OBS_DIM, goal_dim=GOAL_DIM, action_dim=2, hist=HIST, z_dim=3, hidden=(8, 8)
    )


def _expected(policy: Policy, mdp, history: list) -> torch.Tensor:
    frames = history[-1]["f"]
    state = mdp.codec.unflatten(history[-1]["s"])
    observations = mdp.observe(state, history[-1]["a_prev"], history[-1]["xi"], {"f": frames})
    goal = mdp.goal(state, {"f": frames})
    stacked = observations.unsqueeze(1).expand(-1, HIST, -1)
    if len(history) > 1:
        previous = history[-2]
        previous_obs = mdp.observe(
            mdp.codec.unflatten(previous["s"]),
            previous["a_prev"],
            previous["xi"],
            {"f": previous["f"]},
        )
        stacked = torch.cat((previous_obs.unsqueeze(1), observations.unsqueeze(1)), 1)
    return policy(stacked, goal)


def test_runner_restarts_and_acts_like_the_collection_step() -> None:
    env = FakeEnv(num_envs=2)
    env.init_state()
    policy = _policy()
    runner = ActorRunner(policy, env.supermimic_mdp, env.num_envs)
    records = [env.state.info[STATE_KEY]]

    runner.restart(records[0])
    first = runner.act(records[0])
    torch.testing.assert_close(first, _expected(policy, env.mdp, records), rtol=0, atol=0)

    env.step(first)
    records.append(env.state.info[STATE_KEY])
    second = runner.act(records[-1])
    torch.testing.assert_close(second, _expected(policy, env.mdp, records), rtol=0, atol=0)
    assert second.shape == (2, 2) and second.device.type == "cpu"


def test_runner_restarts_only_the_selected_rows() -> None:
    env = FakeEnv(num_envs=3)
    env.init_state()
    runner = ActorRunner(_policy(), env.supermimic_mdp, env.num_envs)
    record = env.state.info[STATE_KEY]
    runner.restart(record)
    for _ in range(3):
        env.step(runner.act(env.state.info[STATE_KEY]))
    before = runner.obs_hist.values.clone()
    refreshed = env.state.info[STATE_KEY]

    runner.restart_rows(refreshed, torch.tensor([1]))

    torch.testing.assert_close(runner.obs_hist.values[[0, 2]], before[[0, 2]], rtol=0, atol=0)
    expected = runner.mdp.observe(
        runner.mdp.codec.unflatten(refreshed["s"][1:2]),
        refreshed["a_prev"][1:2],
        refreshed["xi"][1:2],
        {"f": refreshed["f"][1:2]},
    )
    torch.testing.assert_close(runner.obs_hist.values[1], expected.expand(HIST, -1), rtol=0, atol=0)


class _BiasedObservationMdp(FakeMdp):
    def real_observation(self, state, previous_action, context, aux) -> torch.Tensor:
        return self.observe(state, previous_action, context, aux) + 0.25


def test_runner_uses_the_real_observation_hook() -> None:
    env = FakeEnv(num_envs=2)
    env.mdp = _BiasedObservationMdp()
    env.init_state()
    runner = ActorRunner(_policy(), env.mdp, env.num_envs)

    runner.restart(env.state.info[STATE_KEY])

    expected = env.mdp.real_observation(
        env.mdp.codec.unflatten(env.state.info[STATE_KEY]["s"]),
        env.state.info[STATE_KEY]["a_prev"],
        env.state.info[STATE_KEY]["xi"],
        {"f": env.state.info[STATE_KEY]["f"]},
    )
    torch.testing.assert_close(runner.obs_hist.values[:, 0], expected)


def test_runner_clips_only_when_asked_and_rejects_non_actors() -> None:
    env = FakeEnv(num_envs=2)
    env.init_state()
    record = env.state.info[STATE_KEY]
    clipped = ActorRunner(_policy(), env.supermimic_mdp, env.num_envs, action_clip=0.0)
    clipped.restart(record)
    assert torch.count_nonzero(clipped.act(record)) == 0
    # Any module with the actor's forward does; the shapes fail closed instead.
    linear = ActorRunner(LinearActor(OBS_DIM * HIST), env.supermimic_mdp, env.num_envs)
    linear.restart(record)
    assert linear.act(record).shape == (2, 2)
    with pytest.raises(TypeError, match="does not provide the SuperMimic actor contract"):
        ActorRunner(object(), env.supermimic_mdp, env.num_envs)


def test_current_record_reads_the_state_key() -> None:
    env = FakeEnv(num_envs=2)
    env.init_state()
    assert current_record(env.state.info) is env.state.info[STATE_KEY]
