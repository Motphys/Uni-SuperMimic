from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from unisupermimic.contracts import STATE_KEY, TRANSITION_KEY, TensorSpec
from unisupermimic_g1.visual.evaluation import (
    Commander,
    CommanderActorRunner,
    CommanderCfg,
    CommanderUnsupportedError,
    EvaluationData,
    evaluate_clock,
    evaluate_commander,
)
from unisupermimic_g1.visual.terrain.boxes import padding_boxes


class _Codec:
    action_dim = 1

    def unflatten(self, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
        batch = value.shape[0]
        empty = value.new_zeros(batch, 1)
        return (
            value[:, :3],
            value[:, 3:12].reshape(batch, 3, 3),
            empty,
            empty,
            empty,
            empty,
        )


class _RunnerMdp:
    history_length = 1
    obs_dim = 1
    codec = _Codec()
    aux_schema = {
        "f": TensorSpec((), torch.int64),
        "terrain_id": TensorSpec((), torch.int64),
    }

    def observe(self, state, previous_action, context, aux):
        del previous_action, context, aux
        return state[0].new_zeros(state[0].shape[0], 1)

    def goal(self, state, aux):
        del aux
        return state[0].new_zeros(state[0].shape[0], 16)


class _CapturingActor(nn.Module):
    def forward(self, history: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        del history
        self.goal = goal.clone()
        return goal.new_zeros(goal.shape[0], 1)


class _FrameHook:
    def set_evaluation_frames(self, frames: torch.Tensor) -> None:
        self.frames = frames.clone()


class _Motion:
    def __init__(self, data: EvaluationData) -> None:
        self.position = data.reference_position
        rotation = torch.eye(3).repeat(self.position.shape[0], 1, 1)
        rotation[:, 2, 2] = data.reference_rotation_zz
        self.rotation = rotation

    def ref_state(self, frames: torch.Tensor) -> tuple[torch.Tensor, ...]:
        empty = self.position.new_zeros(*frames.shape, 1)
        return (
            self.position[frames],
            self.rotation[frames],
            empty,
            empty,
            empty,
            empty,
        )


@dataclass
class _State:
    info: dict[str, object]


class _FakeEnv:
    def __init__(self, data: EvaluationData) -> None:
        self.device = torch.device("cpu")
        self.num_envs = 2
        tracking = SimpleNamespace(
            motion=_Motion(data), cfg=SimpleNamespace(term_height=0.2, term_tilt=0.2)
        )
        self.supermimic_mdp = SimpleNamespace(codec=_Codec(), tracking_mdp=tracking)
        self.parkour_evaluation_data = data
        self.visual_command = self
        self.frames = torch.zeros(self.num_envs, dtype=torch.long)
        self.clip_ids = torch.zeros(self.num_envs, dtype=torch.long)
        self.terrain_ids = torch.zeros(self.num_envs, dtype=torch.long)
        self.state: _State | None = None

    def _flat_state(self, frames: torch.Tensor, *, landing: bool = False) -> torch.Tensor:
        position = self.parkour_evaluation_data.reference_position[frames].clone()
        # The final clip crosses its obstacle but falls on its terminal landing state.
        final_clip_last = int(
            (
                self.parkour_evaluation_data.starts[-1]
                + self.parkour_evaluation_data.lengths[-1]
                - 1
            ).item()
        )
        if landing:
            position[frames == final_clip_last, 2] = 0.0
        rotation = torch.eye(3).repeat(frames.numel(), 1, 1).flatten(1)
        return torch.cat((position, rotation), dim=-1)

    def _current(self) -> _State:
        return _State(
            {
                STATE_KEY: {
                    "s": self._flat_state(self.frames),
                    "f": self.frames.clone(),
                    "terrain_id": self.terrain_ids.clone(),
                }
            }
        )

    def reset_to_frames(
        self, frames: torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
        assert env_ids is not None
        self.frames[env_ids] = frames
        ends = self.parkour_evaluation_data.starts + self.parkour_evaluation_data.lengths
        self.clip_ids[env_ids] = torch.bucketize(frames, ends, right=True)
        variants = self.parkour_evaluation_data.terrain_boxes.shape[1]
        self.terrain_ids[env_ids] = self.clip_ids[env_ids] * variants + 8
        self.state = self._current()
        return {}, self.state.info

    def set_evaluation_frames(self, frames: torch.Tensor) -> None:
        self.frames.copy_(frames)

    def step(self, actions: torch.Tensor) -> _State:
        assert actions.shape == (self.num_envs, 1)
        before = self.frames.clone()
        last = (
            self.parkour_evaluation_data.starts[self.clip_ids]
            + self.parkour_evaluation_data.lengths[self.clip_ids]
            - 1
        )
        landing_frames = torch.minimum(before + 1, last)
        s1 = self._flat_state(landing_frames, landing=True)
        reference_z = self.parkour_evaluation_data.reference_position[landing_frames, 2]
        term = (s1[:, 2] - reference_z).abs() > 0.2
        done = term | (landing_frames >= last)
        transition = {
            "s1": s1,
            "f": before,
            "r": torch.ones(self.num_envs),
            "term": term,
            "done": done,
        }
        self.frames.copy_(landing_frames)
        current = self._current()
        # Prove the evaluator consumes terminal s1, not the post-autoreset state.
        current_record = current.info[STATE_KEY]
        assert isinstance(current_record, dict)
        current_record["s"] = torch.where(
            done[:, None], torch.full_like(current_record["s"], -100.0), current_record["s"]
        )
        current.info[TRANSITION_KEY] = transition
        self.state = current
        return current


class _ZeroPolicy:
    def restart(self, record: object) -> None:
        del record

    def act(self, record: object) -> torch.Tensor:
        del record
        return torch.zeros(2, 1)


class _FakeCommanderPolicy(_ZeroPolicy):
    def __init__(self, env: _FakeEnv) -> None:
        self.env = env
        self.route_frame = torch.zeros(env.num_envs, dtype=torch.long)

    def configure(
        self,
        path: torch.Tensor,
        heading: torch.Tensor,
        commands: torch.Tensor,
        lengths: torch.Tensor,
        obstacles: object,
        starts: torch.Tensor,
    ) -> None:
        del path, heading, commands, obstacles
        self.lengths = lengths
        self.starts = starts
        self.route_frame.fill_(-1)

    def act(self, record: object) -> torch.Tensor:
        del record
        self.route_frame.copy_(torch.minimum(self.route_frame + 1, self.lengths - 1))
        self.env.set_evaluation_frames(self.starts + self.route_frame)
        return torch.zeros(2, 1)


class _StuckCommanderPolicy(_FakeCommanderPolicy):
    def act(self, record: object) -> torch.Tensor:
        del record
        self.route_frame.zero_()
        self.env.set_evaluation_frames(self.starts)
        return torch.zeros(2, 1)


def _data() -> EvaluationData:
    lengths = torch.tensor([5, 3, 6])
    starts = torch.tensor([0, 5, 8])
    positions = []
    for length in lengths.tolist():
        x = torch.linspace(0.0, 2.0, length)
        positions.append(torch.stack((x, torch.zeros_like(x), torch.ones_like(x)), dim=-1))
    reference = torch.cat(positions)
    boxes = padding_boxes(1).repeat(3, 9, 1, 1)
    obstacle = torch.tensor([1.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.5])
    boxes[0, 8, 0] = obstacle
    boxes[2, 8, 0] = torch.tensor([0.8, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0, 0.3, 1.0, 0.5])
    return EvaluationData(
        names=("crosses", "flat", "crosses_then_falls"),
        starts=starts,
        lengths=lengths,
        reference_position=reference,
        reference_rotation_zz=torch.ones(reference.shape[0]),
        reference_heading=torch.zeros(reference.shape[0]),
        directions=torch.nn.functional.one_hot(
            torch.ones(reference.shape[0], dtype=torch.long), 15
        ).float(),
        terrain_boxes=boxes,
    )


def test_clock_rollout_handles_lengths_autoreset_s1_and_zero_obstacle_exclusion() -> None:
    result = evaluate_clock(_FakeEnv(_data()), _ZeroPolicy())

    assert result["num_clips"] == 3
    assert result["clips_with_obstacles"] == 2
    assert result["crossed_all"] == 2
    assert result["crossed_all_on_feet"] == 1
    assert result["lost"] == 1
    assert result["per_clip"]["flat"]["obstacles"] == 0
    assert result["per_clip"]["crosses"]["transitions"] == 4
    assert result["per_clip"]["flat"]["transitions"] == 2
    fallen = result["per_clip"]["crosses_then_falls"]
    assert fallen["crossed"] == fallen["obstacles"] == 1
    assert fallen["finished"] and fallen["lost"] and not fallen["on_feet"]
    assert fallen["end_reason"] == "clip_end"
    assert fallen["requested_frame"] == fallen["last_frame"]


def test_commander_rollout_uses_progress_reference_and_keeps_official_score() -> None:
    env = _FakeEnv(_data())
    result = evaluate_commander(env, _FakeCommanderPolicy(env))
    assert result["mode"] == "commander"
    assert result["crossed_all_on_feet"] == 1
    assert result["unfinished"] == 0
    assert all(row["step_limit"] > row["full_transitions"] for row in result["per_clip"].values())


def test_commander_time_limit_marks_routes_unfinished() -> None:
    env = _FakeEnv(_data())
    result = evaluate_commander(env, _StuckCommanderPolicy(env))
    assert result["unfinished"] == 3
    assert {row["end_reason"] for row in result["per_clip"].values()} == {"time_limit"}
    assert all(row["transitions"] == row["step_limit"] for row in result["per_clip"].values())


def test_commander_fails_closed_without_public_reference_hook() -> None:
    env = _FakeEnv(_data())
    del env.visual_command
    with pytest.raises(CommanderUnsupportedError, match="set_evaluation_frames"):
        evaluate_commander(env, _FakeCommanderPolicy(env))


def test_official_commander_steers_back_to_route() -> None:
    cfg = CommanderCfg(smooth=0.0)
    x = 0.02 * torch.arange(6, dtype=torch.float32)
    path = torch.stack((x, torch.zeros(6)), dim=-1)[None]
    heading = torch.zeros(1, 6)
    commands = torch.ones(1, 6, dtype=torch.long)
    lengths = torch.tensor([6])
    empty = torch.zeros(1, 0, dtype=torch.bool)
    obstacles = SimpleNamespace(
        exists=empty,
        first=torch.zeros(1, 0, dtype=torch.long),
        last=torch.zeros(1, 0, dtype=torch.long),
    )
    commander = Commander(cfg, 0.02, "cpu")
    commander.reset(path, heading, commands, lengths, obstacles)
    _, command = commander(torch.tensor([[0.0, 1.0]]), torch.zeros(1))
    assert command.item() == 4


def test_commander_actor_runner_overrides_direction_and_calls_public_frame_hook() -> None:
    actor = _CapturingActor()
    hook = _FrameHook()
    runner = CommanderActorRunner(
        actor,
        _RunnerMdp(),
        hook,
        1,
        cfg=CommanderCfg(),
        device="cpu",
        action_clip=None,
    )
    x = 0.02 * torch.arange(4, dtype=torch.float32)
    path = torch.stack((x, torch.zeros(4)), dim=-1)[None]
    empty = torch.zeros(1, 0, dtype=torch.bool)
    obstacles = SimpleNamespace(
        exists=empty,
        first=torch.zeros(1, 0, dtype=torch.long),
        last=torch.zeros(1, 0, dtype=torch.long),
    )
    runner.configure(
        path,
        torch.zeros(1, 4),
        torch.ones(1, 4, dtype=torch.long),
        torch.tensor([4]),
        obstacles,
        torch.tensor([10]),
    )
    rotation = torch.eye(3).flatten()[None]
    record = {
        "s": torch.cat((torch.tensor([[0.0, 0.0, 1.0]]), rotation), dim=-1),
        "f": torch.tensor([10]),
        "terrain_id": torch.tensor([8]),
    }
    runner.restart(record)
    runner.act(record)
    assert hook.frames.tolist() == [10]
    assert actor.goal[0, -15:].argmax().item() == 1
