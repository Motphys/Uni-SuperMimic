"""Progress-commander behavior and independent visual rollout contracts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

import unisupermimic_g1.visual.evaluate as visual_evaluate
from unisupermimic.contracts import STATE_KEY, TRANSITION_KEY
from unisupermimic_g1.visual.commander import (
    DIRECTION_TURN_RATE,
    Commander,
    CommanderCfg,
)
from unisupermimic_g1.visual.crossing import find_obstacles
from unisupermimic_g1.visual.evaluate import evaluate, summarize

_DT = 0.02
_STAND, _FORWARD, _LEFT_45, _RIGHT_45 = 0, 1, 2, 4


def _boxes(*boxes: torch.Tensor) -> torch.Tensor:
    padding = torch.zeros(10)
    padding[2] = -1000.0
    rows = [*boxes, padding]
    return torch.stack(rows).unsqueeze(0)


def _route(*legs: tuple[int, float, float]) -> tuple[torch.Tensor, ...]:
    x = y = heading = 0.0
    positions, headings, commands = [], [], []
    for command, seconds, speed in legs:
        for _ in range(round(seconds / _DT)):
            positions.append((x, y))
            headings.append(heading)
            commands.append(command)
            x += speed * math.cos(heading) * _DT
            y += speed * math.sin(heading) * _DT
            heading += math.radians(DIRECTION_TURN_RATE[command]) * _DT
    return (
        torch.tensor(positions).unsqueeze(0),
        torch.tensor(headings).unsqueeze(0),
        torch.tensor(commands).unsqueeze(0),
    )


def _commander(
    route: tuple[torch.Tensor, ...],
    boxes: torch.Tensor | None = None,
    **overrides: Any,
) -> Commander:
    path, heading, commands = route
    commander = Commander(CommanderCfg(**overrides), _DT, "cpu")
    lengths = torch.tensor([path.shape[1]])
    boxes = _boxes() if boxes is None else boxes
    obstacles = find_obstacles(path, lengths, boxes, 25)
    commander.reset(path, heading, commands, lengths, obstacles)
    return commander


def _give(
    commander: Commander,
    x: float,
    y: float = 0.0,
    yaw: float = 0.0,
) -> tuple[int, int]:
    frame, command = commander(torch.tensor([[x, y]]), torch.tensor([yaw]))
    return int(frame), int(command)


def _follow(
    commander: Commander,
    route: tuple[torch.Tensor, ...],
    steps: range,
) -> tuple[int, int]:
    path, heading, _ = route
    given = (0, 0)
    for step in steps:
        x, y = path[0, step].tolist()
        given = _give(commander, x, y, float(heading[0, step]))
    return given


def test_on_time_robot_gets_recorded_direction_at_its_progress() -> None:
    route = _route(
        (_STAND, 1.0, 0.0),
        (_FORWARD, 2.0, 0.8),
        (_LEFT_45, 2.0, 0.8),
        (_FORWARD, 1.0, 0.8),
        (_STAND, 1.0, 0.0),
    )
    commander = _commander(route)
    for step in range(1, route[0].shape[1]):
        frame, command = _follow(commander, route, range(step, step + 1))
        assert frame == step
        assert command == int(route[2][0, step])


def test_slow_robot_turns_where_route_turns_not_where_clock_turns() -> None:
    route = _route((_FORWARD, 2.0, 0.8), (_LEFT_45, 2.0, 0.8))
    path = route[0]
    commander = _commander(route)
    turn_at = float(path[0, 100, 0])
    given = []
    for step in range(1, 160):
        x = 0.6 * step * _DT
        if x > turn_at:
            break
        frame, command = _give(commander, x)
        assert abs(float(path[0, frame, 0]) - x) <= 0.009
        given.append((x, command))
    assert len(given) > 120
    assert all(command == _FORWARD for x, command in given if x < turn_at - 0.01)
    assert _give(commander, turn_at + 0.01)[1] == _LEFT_45


def test_turn_progress_waits_for_heading_not_position() -> None:
    route = _route((_FORWARD, 1.0, 0.8), (_LEFT_45, 2.0, 0.8), (_FORWARD, 2.0, 0.8))
    commander = _commander(route, engage=math.pi)
    _follow(commander, route, range(1, 51))
    frame, command = 0, 0
    for step in range(60):
        frame, command = _give(commander, 0.8 + 0.8 * step * _DT)
    assert command == _LEFT_45
    assert math.isclose(float(route[1][0, frame]), math.radians(10.0), abs_tol=0.02)
    for _ in range(100):
        frame, command = _give(commander, 5.0, yaw=math.radians(90.0))
    assert frame >= 150
    assert command == _FORWARD


def test_turning_on_the_spot_does_not_keep_turning_forever() -> None:
    route = _route((_FORWARD, 1.0, 0.8), (_LEFT_45, 2.0, 0.8), (_FORWARD, 2.0, 0.8))
    commander = _commander(route, engage=math.pi)
    _follow(commander, route, range(1, 51))
    yaws = route[1][0, 50:170].tolist()
    given = [_give(commander, 0.8, yaw=yaw) for yaw in yaws]
    turning = [command for _, command in given].count(_LEFT_45)
    assert 95 <= turning <= 105
    assert given[-1] == (150, _FORWARD)


def test_standstill_progress_advances_with_time() -> None:
    route = _route((_STAND, 1.0, 0.0), (_FORWARD, 1.0, 0.8))
    commander = _commander(route)
    for step in range(1, 51):
        assert _give(commander, 0.0) == (step, _STAND if step < 50 else _FORWARD)
    frame, command = 0, 0
    for _ in range(60):
        frame, command = _give(commander, 0.0)
    assert float(route[0][0, frame, 0]) < 0.25
    assert command == _FORWARD


def test_slow_shuffle_uses_hysteresis() -> None:
    commander = _commander(_route((_FORWARD, 1.0, 0.0), (_FORWARD, 1.0, 0.35), (_FORWARD, 2, 0.8)))
    frame = 0
    for _ in range(95):
        frame, _ = _give(commander, 0.0)
    assert frame == 95

    route = _route((_FORWARD, 1.0, 0.8), (_FORWARD, 1.0, 0.35), (_FORWARD, 2, 0.8))
    commander = _commander(route)
    for step in range(1, 60):
        _give(commander, 0.8 * step * _DT)
    for _ in range(60):
        frame, _ = _give(commander, 0.8 * 59 * _DT)
    assert abs(float(route[0][0, frame, 0]) - 0.8 * 59 * _DT) < 0.01


def test_progress_reach_window_and_route_end_are_bounded() -> None:
    commander = _commander(_route((_FORWARD, 4.0, 0.8)), reach=2)
    assert [_give(commander, 3.0)[0] for _ in range(3)] == [2, 4, 6]

    route = _route((_FORWARD, 1.0, 0.8), (_FORWARD, 0.1, -1.0), (_FORWARD, 2, 0.8))
    commander = _commander(route)
    for step in range(1, 150):
        frame, _ = _give(commander, 0.8 * step * _DT)
    assert frame > 100
    caught = _commander(route, window=2 * _DT)
    for step in range(1, 150):
        frame, _ = _give(caught, 0.8 * step * _DT)
    assert frame <= 50

    route = _route((_FORWARD, 1.0, 0.8), (_STAND, 0.2, 0.0))
    commander = _commander(route)
    for _ in range(100):
        frame, command = _give(commander, 5.0)
    assert frame == route[0].shape[1] - 1 == int(commander.last[0])
    assert command == _STAND


def test_straight_segments_steer_back_with_hysteresis() -> None:
    route = _route((_FORWARD, 6.0, 0.8))

    def settle(y: float, yaw: float) -> int:
        commander = _commander(route)
        command = 0
        for step in range(1, 40):
            _, command = _give(commander, 0.8 * step * _DT, y, yaw)
        return command

    assert settle(0.0, 0.0) == _FORWARD
    assert settle(0.5, 0.0) == _RIGHT_45
    assert settle(-0.5, 0.0) == _LEFT_45
    assert settle(0.0, math.radians(20.0)) == _RIGHT_45
    assert settle(0.0, math.radians(-20.0)) == _LEFT_45
    assert settle(0.3, -math.atan(0.3 / 0.8)) == _FORWARD

    commander = _commander(_route((_FORWARD, 8.0, 0.8)), smooth=0.0)
    assert _give(commander, 0.1, yaw=math.radians(-18.0))[1] == _LEFT_45
    assert _give(commander, 0.2, yaw=math.radians(-8.0))[1] == _LEFT_45
    assert _give(commander, 0.3, yaw=math.radians(-3.0))[1] == _FORWARD
    assert _give(commander, 0.4, yaw=math.radians(-8.0))[1] == _FORWARD


def test_obstacle_neighbourhood_and_nonstraight_commands_are_not_swapped() -> None:
    route = _route((_FORWARD, 8.0, 0.8))
    box = torch.tensor([3.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.4])
    commander = _commander(route, _boxes(box))
    given = {}
    for step in range(1, route[0].shape[1]):
        x = 0.8 * step * _DT
        given[round(x, 3)] = _give(commander, x, 0.5)[1]
    assert all(command == _RIGHT_45 for x, command in given.items() if 0.5 < x < 1.7)
    assert all(command == _FORWARD for x, command in given.items() if 1.8 < x < 4.2)
    assert all(command == _RIGHT_45 for x, command in given.items() if 4.6 < x < 6.0)

    for command in (_STAND, _LEFT_45, 11):
        route = _route((command, 2.0, 0.8))
        commander = _commander(route)
        for step in range(1, route[0].shape[1]):
            x, y = route[0][0, step].tolist()
            heading = float(route[1][0, step])
            assert _give(commander, x - 0.6, y + 0.6, heading + 0.5)[1] == command


class _Codec:
    @staticmethod
    def unflatten(state: torch.Tensor) -> tuple[torch.Tensor, ...]:
        rotation = torch.eye(3).expand(state.shape[0], -1, -1)
        zeros = state[:, :1].expand(-1, 3)
        return state[:, :3], rotation, zeros, zeros, zeros, zeros


class _Motion:
    names = ["clip"]
    clip_start = torch.tensor([0])
    clip_len = torch.tensor([4])
    clip_end = torch.tensor([3])
    root_p = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    root_R = torch.eye(3).expand(4, -1, -1)  # noqa: N815
    command = torch.nn.functional.one_hot(torch.ones(4, dtype=torch.long), 15).float()

    @staticmethod
    def terrain_for(clips: torch.Tensor, variants: torch.Tensor) -> torch.Tensor:
        assert clips.tolist() == [0]
        assert variants.tolist() == [8]
        return _boxes()


class _Command:
    def __init__(self) -> None:
        self.f = torch.zeros(1, dtype=torch.long)


class _Runner:
    def __init__(self) -> None:
        self.frames: list[int] = []
        self.directions: list[torch.Tensor] = []
        self.direction: torch.Tensor | None = None

    def restart(self, record: dict[str, torch.Tensor]) -> None:
        self.frames.clear()
        self.directions.clear()
        self.direction = None

    def set_direction(self, direction: torch.Tensor | None) -> None:
        self.direction = direction

    def act(self, record: dict[str, torch.Tensor]) -> torch.Tensor:
        self.frames.append(int(record["f"][0]))
        if self.direction is not None:
            self.directions.append(self.direction.clone())
        return torch.zeros(1, 1)


class _Env:
    device = "cpu"
    num_envs = 1
    step_dt = 0.02

    def __init__(self, speed: float) -> None:
        self.speed = speed
        self.motion = _Motion()
        self.command = _Command()
        self.supermimic_mdp = type("Mdp", (), {"motion": self.motion, "codec": _Codec()})()
        self.command_manager = type("Commands", (), {"get_term": lambda self, name: self_command})()
        self_command = self.command
        self.position = torch.zeros(1, 3)
        self.resets = 0

    def _record(self) -> dict[str, torch.Tensor]:
        return {"s": self.position.clone(), "f": self.command.f.clone()}

    def reset(self, *, seed: int) -> None:
        assert seed == 7
        self.resets += 1

    def reset_to_frames(self, frames: torch.Tensor) -> tuple[None, dict[str, Any]]:
        self.command.f.copy_(frames)
        self.position.zero_()
        return None, {STATE_KEY: self._record()}

    def step(self, action: torch.Tensor) -> Any:
        assert action.shape == (1, 1)
        frame = self.command.f.clone()
        done = frame >= self.motion.clip_end
        self.position[:, 0] += self.speed
        self.command.f.copy_(torch.where(done, torch.zeros_like(frame), frame + 1))
        transition = {"r": torch.full((1,), 0.1), "done": done}
        info = {STATE_KEY: self._record(), TRANSITION_KEY: transition}
        return type("NextState", (), {"info": info})()


def _fake_tracking(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[_Runner], list[int]]:
    runners: list[_Runner] = []
    lost_frames: list[int] = []

    def make_runner(*args: Any) -> _Runner:
        runner = _Runner()
        runners.append(runner)
        return runner

    def tracking(mdp: Any, record: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        zero = record["f"].float()
        return {"body_global_error": zero, "body_local_error": zero, "joint_error": zero}

    def lost(mdp: Any, record: dict[str, torch.Tensor]) -> torch.Tensor:
        lost_frames.append(int(record["f"][0]))
        return torch.zeros(1, dtype=torch.bool)

    monkeypatch.setattr(visual_evaluate, "_make_runner", make_runner)
    monkeypatch.setattr(visual_evaluate, "_tracking_errors", tracking)
    monkeypatch.setattr(visual_evaluate, "_lost", lost)
    return runners, lost_frames


def test_clock_and_commander_are_separate_rollouts_with_15d_direction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runners, lost_frames = _fake_tracking(monkeypatch)
    env = _Env(speed=0.6)
    clock = evaluate(env, {}, schedule="clock", eval_seed=7)
    clock_lost_frames = lost_frames.copy()
    lost_frames.clear()
    commander = evaluate(env, {}, schedule="commander", eval_seed=7)

    assert env.resets == 2
    assert runners[0].frames == [0, 1, 2, 3]
    assert runners[1].frames == [0, 1, 1, 2, 2, 3]
    assert clock_lost_frames == runners[0].frames
    assert lost_frames == runners[1].frames
    assert not runners[0].directions
    assert len(runners[1].directions) == 6
    for direction in runners[1].directions:
        assert direction.shape == (1, 15)
        expected = torch.nn.functional.one_hot(torch.tensor([1]), 15).float()
        torch.testing.assert_close(direction, expected)
    assert clock["per_clip"]["clip"]["steps"] == 4
    assert commander["per_clip"]["clip"]["steps"] == 6
    assert commander["per_clip"]["clip"]["full_steps"] == 4
    assert commander["per_clip"]["clip"]["finished"]
    assert commander["unfinished"] == 0
    assert commander["time_limit"] == 1.5


def test_commander_stops_at_one_and_a_half_clip_lengths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_tracking(monkeypatch)
    result = evaluate(_Env(speed=0.0), {}, schedule="commander", eval_seed=7)
    row = result["per_clip"]["clip"]
    assert row["steps"] == math.ceil(1.5 * row["full_steps"]) == 6
    assert not row["finished"]
    assert result["unfinished"] == 1


def test_php_clock_scores_can_be_averaged_without_commander(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for iteration, score in enumerate((20.0, 30.0, 40.0, 50.0), start=1):
        (tmp_path / f"it{iteration}_clock.json").write_text(
            json.dumps({"crossed_all_on_feet": score}), encoding="utf-8"
        )
    result = summarize(tmp_path, schedules=("clock",))
    assert result["schedules"] == ["clock"]
    assert result["final"] == pytest.approx(35.0)
    assert result["final_complete"]

    visual_evaluate.main(["--score-dir", str(tmp_path), "--schedule", "clock"])
    cli_result = json.loads(capsys.readouterr().out)
    assert cli_result["schedules"] == ["clock"]
    assert cli_result["final"] == pytest.approx(35.0)
