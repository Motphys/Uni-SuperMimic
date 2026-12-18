"""CPU-only contracts for SuperVisualMimic crossing and headline aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from unisupermimic_g1.visual.crossing import Crossings, find_obstacles, footprint
from unisupermimic_g1.visual.evaluate import (
    VisionActorRunner,
    combine_results,
    full_clip_end,
    full_clip_reward,
    headline_success,
    summarize,
    summarize_clips,
    validate_profile,
)


def _box(x: float = 1.0, y: float = 0.0, yaw: float = 0.0) -> torch.Tensor:
    box = torch.zeros(10)
    box[:3] = torch.tensor((x, y, 0.1))
    box[3] = torch.cos(torch.tensor(yaw / 2))
    box[6] = torch.sin(torch.tensor(yaw / 2))
    box[7:10] = torch.tensor((1.0, 1.0, 0.2))
    return box


def _one_obstacle() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    path = torch.tensor([[[0.0, 0.0], [0.75, 0.0], [1.25, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    lengths = torch.tensor([5])
    boxes = _box().reshape(1, 1, 10)
    return path, lengths, boxes


def _clip(
    *,
    success: bool,
    obstacles: int = 1,
    crossed: int = 1,
    lost: bool = False,
    normalized_return: float = 0.5,
    full_steps: int = 10,
    category: str | None = None,
) -> dict:
    row = {
        "success": success,
        "obstacles": obstacles,
        "crossed": crossed,
        "lost": lost,
        "normalized_return": normalized_return,
        "body_global_error": 0.2,
        "body_local_error": 0.1,
        "joint_error": 0.3,
        "elapsed_seconds": 1.0,
        "full_steps": full_steps,
    }
    if category is not None:
        row["category"] = category
    return row


def test_footprint_includes_edges_excludes_padding_and_respects_yaw() -> None:
    rotated = _box(yaw=torch.pi / 2)
    rotated[7:9] = torch.tensor((2.0, 1.0))
    boxes = torch.stack((_box(), rotated, _box()))
    boxes[2, 2] = -1000.0
    points = torch.tensor([[0.5, 0.0], [1.5, 0.0], [1.0, 0.5], [1.0, 1.0]])
    above = footprint(points[None], boxes[None])[0]
    assert above[:, 0].tolist() == [True, True, True, False]
    assert above[3, 1]
    assert not above[:, 2].any()


def test_find_obstacles_gap_exit_point_and_direction() -> None:
    path = torch.tensor([[[float(index), 0.0] for index in (0, 1, 2, 3, 4, 7, 8, 9, 10, 13)]])
    lengths = torch.tensor([path.shape[1]])
    boxes = torch.stack((_box(1.5), _box(7.5))).reshape(1, 2, 10)
    obstacles = find_obstacles(path, lengths, boxes, gap=2)
    assert obstacles.exists.shape == (1, 1)
    assert (obstacles.first.item(), obstacles.last.item()) == (1, 6)
    assert obstacles.boxes[0, 0].tolist() == [True, True]
    torch.testing.assert_close(obstacles.exit_point[0, 0], torch.tensor([9.0, 0.0]))
    torch.testing.assert_close(obstacles.exit_heading[0, 0], torch.tensor([1.0, 0.0]))

    split = find_obstacles(path, lengths, boxes, gap=1)
    assert split.exists.shape == (1, 2)


def test_find_obstacles_supports_obstacle_free_clips() -> None:
    path = torch.zeros(2, 3, 2)
    lengths = torch.tensor([3, 3])
    boxes = _box().reshape(1, 1, 10).expand(2, -1, -1)
    obstacles = find_obstacles(path, lengths, boxes, gap=25)
    assert obstacles.exists.shape == (2, 0)
    crossings = Crossings(obstacles, boxes)
    crossings.update(torch.zeros(2, 2))
    assert crossings.count.tolist() == [0, 0]
    assert crossings.crossed.tolist() == [0, 0]


def test_crossing_requires_entry_then_exit_half_metre_in_reference_direction() -> None:
    path, lengths, boxes = _one_obstacle()
    obstacles = find_obstacles(path, lengths, boxes, gap=25)
    crossings = Crossings(obstacles, boxes, beyond=0.5)

    crossings.update(torch.tensor([[2.499, 0.0]]))
    assert crossings.crossed.item() == 0
    crossings.update(torch.tensor([[2.5, 0.0]]))
    assert crossings.crossed.item() == 0, (
        "jumping beyond the box without entering is not a crossing"
    )
    crossings.update(torch.tensor([[1.0, 0.0]]))
    assert crossings.crossed.item() == 0, "being above the box alone is not a crossing"
    crossings.update(torch.tensor([[2.499, 0.0]]))
    assert crossings.crossed.item() == 0
    crossings.update(torch.tensor([[2.5, 0.0]]))
    assert crossings.crossed.item() == 1
    assert crossings.crossed_mask.item() == 1


def test_crossing_boundary_is_projection_not_radial_distance() -> None:
    path, lengths, boxes = _one_obstacle()
    obstacles = find_obstacles(path, lengths, boxes, gap=25)
    crossings = Crossings(obstacles, boxes, beyond=0.5)
    crossings.update(torch.tensor([[1.0, 0.0]]))
    crossings.update(torch.tensor([[2.0, 2.0]]))
    assert crossings.crossed.item() == 0


def test_headline_uses_final_lost_not_any_intermediate_deviation() -> None:
    obstacles = torch.tensor([1, 1, 1, 1, 0])
    crossed = torch.tensor([1, 1, 0, 1, 0])
    final_lost = torch.tensor([False, True, False, False, True])
    expected = torch.tensor([True, False, False, True, False])
    assert torch.equal(headline_success(obstacles, crossed, final_lost), expected)

    summary = summarize_clips(
        {
            "recovered": _clip(success=True, lost=False),
            "down_at_end": _clip(success=False, lost=True),
            "missed": _clip(success=False, crossed=0),
            "no_boxes": _clip(success=False, obstacles=0, crossed=0),
        }
    )
    assert summary["crossed_all_on_feet"] == 1
    assert summary["crossed_all"] == 2
    assert summary["clips_with_obstacles"] == 3
    assert summary["success_rate"] == pytest.approx(1 / 3)
    assert summary["normalized_return_frame_weighted"] == pytest.approx(0.5)


def test_summary_rejects_inconsistent_success() -> None:
    with pytest.raises(ValueError, match="inconsistent success"):
        summarize_clips({"bad": _clip(success=True, lost=True)})


def _write_score(directory: Path, iteration: int, schedule: str, score: float) -> None:
    (directory / f"it{iteration}_{schedule}.json").write_text(
        json.dumps({"crossed_all_on_feet": score, "checkpoint": f"ckpt_{iteration}.pt"})
    )


def test_score_means_two_schedules_then_last_four_snapshots(tmp_path: Path) -> None:
    for iteration, clock, commander in (
        (100, 100.0, 100.0),
        (200, 10.0, 20.0),
        (300, 20.0, 40.0),
        (400, 30.0, 60.0),
        (500, 40.0, 80.0),
    ):
        _write_score(tmp_path, iteration, "clock", clock)
        _write_score(tmp_path, iteration, "commander", commander)
    result = summarize(tmp_path)
    assert [row["mean"] for row in result["snapshots"]] == [100, 15, 30, 45, 60]
    assert result["final_over"] == [200, 300, 400, 500]
    assert result["final"] == pytest.approx(37.5)
    assert result["final_complete"]


def test_clock_only_score_reserves_commander_and_never_mixes_it(tmp_path: Path) -> None:
    for iteration in (100, 200, 300, 400):
        _write_score(tmp_path, iteration, "clock", float(iteration))
    result = summarize(tmp_path)
    assert result["schedules"] == ["clock", "commander"]
    assert all(row["commander"] is None for row in result["snapshots"])
    assert all(row["mean"] is None and not row["complete"] for row in result["snapshots"])
    assert result["final"] is None
    assert not result["final_complete"]


def test_official_main_and_php20_profile_counts() -> None:
    singles = {f"single_{index}": _clip(success=True, category="single") for index in range(83)}
    courses = {
        f"course_{index}": _clip(success=False, crossed=0, category="courses")
        for index in range(102)
    }
    main = combine_results(
        [
            {
                "per_clip": {**singles, **courses},
                "variant": 8,
                "checkpoint": "ckpt.pt",
                "schedule": "clock",
                "eval_seed": 7,
                "elapsed_seconds": 2.0,
            }
        ],
        profile="main",
    )
    assert main["num_clips"] == 185
    assert main["categories"]["single"]["num_clips"] == 83
    assert main["categories"]["courses"]["num_clips"] == 102
    assert main["checkpoint"] == "ckpt.pt"
    assert main["variant"] == 8
    assert main["schedule"] == "clock"
    assert main["eval_seed"] == 7
    main["per_clip"].update(
        {
            f"open_{index}": _clip(success=False, obstacles=0, crossed=0, category="open")
            for index in range(111)
        }
    )
    full_main = combine_results([main], profile="main")
    assert full_main["num_clips"] == 296
    assert full_main["clips_with_obstacles"] == 185

    def variant_result(variant: int, *, full_pack: bool = False) -> dict:
        per_clip = {f"php_{index}": _clip(success=True) for index in range(20)}
        if full_pack:
            per_clip.update(
                {
                    f"open_{index}": _clip(success=False, obstacles=0, crossed=0)
                    for index in range(10)
                }
            )
        return {
            "variant": variant,
            "checkpoint": "ckpt.pt",
            "schedule": "clock",
            "eval_seed": 7,
            "elapsed_seconds": 2.0,
            "per_clip": per_clip,
        }

    php = combine_results([variant_result(8), variant_result(9)], profile="php20")
    assert php["num_clips"] == 40
    assert len(php["per_clip"]) == 40
    assert "php_0@variant8" in php["per_clip"]
    assert php["eval_seeds"] == [7, 7]
    full_php = combine_results(
        [variant_result(8, full_pack=True), variant_result(9, full_pack=True)],
        profile="php20",
    )
    assert full_php["num_clips"] == 60
    assert full_php["clips_with_obstacles"] == 40
    with pytest.raises(ValueError, match="variants 8 and 9"):
        validate_profile(combine_results([variant_result(8), variant_result(7)]), "php20")


def test_full_clip_terms_include_last_frame_and_clamp_final_reward() -> None:
    class FakeMdp:
        @staticmethod
        def reward(state, aux, action, previous_action):
            assert state == "state"
            assert action == "action"
            assert previous_action == "previous"
            return aux["f"].float()

    command = type(
        "Command",
        (),
        {
            "f": torch.tensor([3, 4, 5]),
            "a_prev": "previous",
            "mdp": FakeMdp(),
            "state": lambda self: "state",
        },
    )()
    command.motion = type(
        "Motion",
        (),
        {
            "clip_id": torch.tensor([0, 0, 0, 0, 0, 0]),
            "clip_end": torch.tensor([4]),
        },
    )()
    env = type(
        "Env",
        (),
        {
            "command_manager": type("Commands", (), {"get_term": lambda self, name: command})(),
            "action_manager": type("Actions", (), {"action": "action"})(),
        },
    )()
    assert full_clip_end(env).tolist() == [False, True, True]
    # The fake's out-of-range third row is only for the predicate; real clips reset at row two.
    command.f = torch.tensor([3, 4])
    torch.testing.assert_close(full_clip_reward(env), torch.tensor([4.0, 4.0]))


def test_vision_runner_builds_depth_and_command_without_motion_goal() -> None:
    vision = torch.arange(2 * 5061, dtype=torch.float32).reshape(2, 5061)

    class FakeMdp:
        goal_dim = 5731
        codec = type("Codec", (), {"unflatten": lambda self, state: state})()

        @staticmethod
        def _vision_goal(state, aux):
            assert state == "state"
            assert set(aux) == {"f"}
            torch.testing.assert_close(aux["f"], torch.tensor([4, 5]))
            return vision

    runner = type("Runner", (), {"mdp": FakeMdp(), "device": "cpu", "_aux_names": ("f",)})()
    goal = VisionActorRunner._goal(runner, {"s": "state", "f": torch.tensor([4, 5])})
    assert goal.shape == (2, 5731)
    assert goal[:, :670].count_nonzero() == 0
    torch.testing.assert_close(goal[:, 670:], vision)
