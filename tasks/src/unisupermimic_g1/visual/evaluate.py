"""SuperVisualMimic held-out evaluation and last-four-snapshot scoring.

The rollout is vision-only, starts every clip at frame zero, and uses terrain
variant 8 or 9. The environment factory disables height, tilt, and far
terminations as well as proprioceptive noise and domain randomization; depth
noise and the trained 3/4-frame sensing lag remain enabled. The clock schedule
uses the commands recorded in the clip. The commander schedule selects commands
by the robot's progress along the reference route, scores against that progress,
and allows 1.5 times the clip length. The schedules always run separately.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

from unisupermimic.contracts import STATE_KEY, TRANSITION_KEY
from unisupermimic.contracts.geometry import matmul, matvec, yaw_mat
from unisupermimic.inference import ActorRunner

from .commander import Commander, CommanderCfg
from .crossing import CrossingCfg, Crossings, find_obstacles
from .policy import MOTION_GOAL_DIM, VISION_COMMAND_DIM

HEADLINE = "crossed_all_on_feet"
SCHEDULES = ("clock", "commander")
FINAL_SNAPSHOTS = 4
VARIANTS = (8, 9)
MAIN_CLIP_COUNT = 185
PHP20_CLIP_COUNT = 20


class VisionActorRunner(ActorRunner):
    """Build depth and direction goals; the unused motion-goal segment stays zero."""

    def set_direction(self, direction: torch.Tensor | None) -> None:
        """Override the next and subsequent goals' 15-way directions, or restore the clock."""
        self._direction = direction

    def _goal(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor:
        aux = {name: record[name] for name in self._aux_names}
        state = self.mdp.codec.unflatten(record["s"])
        vision = getattr(self.mdp, "_vision_goal")(state, aux)
        direction = getattr(self, "_direction", None)
        if direction is not None:
            if direction.shape != (vision.shape[0], VISION_COMMAND_DIM):
                raise ValueError("commander direction must have shape (batch, 15)")
            vision = vision.clone()
            vision[:, -VISION_COMMAND_DIM:] = direction.to(vision)
        goal = vision.new_zeros((vision.shape[0], self.mdp.goal_dim))
        goal[:, MOTION_GOAL_DIM:] = vision
        return goal.to(self.device)


def headline_success(
    obstacles: torch.Tensor,
    crossed: torch.Tensor,
    lost: torch.Tensor,
) -> torch.Tensor:
    """Cross every obstacle and be on the feet at the final recorded state."""
    return (obstacles > 0) & (crossed == obstacles) & ~lost.bool()


def summarize_clips(per_clip: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-clip metrics without treating obstacle-free clips as successes."""
    if not per_clip:
        raise ValueError("visual evaluation needs at least one clip")
    rows = list(per_clip.values())
    with_obstacles = [int(row["obstacles"]) > 0 for row in rows]
    crossed_all = [
        has and int(row["crossed"]) == int(row["obstacles"])
        for row, has in zip(rows, with_obstacles, strict=True)
    ]
    lost = [bool(row["lost"]) for row in rows]
    success = [
        all_crossed and not down for all_crossed, down in zip(crossed_all, lost, strict=True)
    ]
    for index, row in enumerate(rows):
        if "success" in row and bool(row["success"]) != success[index]:
            raise ValueError(f"inconsistent success for clip at index {index}")

    summary: dict[str, Any] = {
        "score": HEADLINE,
        "num_clips": len(rows),
        "success": sum(success),
        HEADLINE: sum(success),
        "success_rate": sum(success) / max(sum(with_obstacles), 1),
        "clips_with_obstacles": sum(with_obstacles),
        "crossed_all": sum(crossed_all),
        "lost": sum(lost),
        "normalized_return": _mean(row["normalized_return"] for row in rows),
        "normalized_return_frame_weighted": _weighted_return(rows),
        "body_global_error": _mean(row["body_global_error"] for row in rows),
        "body_local_error": _mean(row["body_local_error"] for row in rows),
        "joint_error": _mean(row["joint_error"] for row in rows),
        "elapsed_seconds": sum(float(row["elapsed_seconds"]) for row in rows),
    }
    categories = sorted({str(row.get("category", "all")) for row in rows})
    if len(categories) > 1:
        summary["categories"] = {
            category: summarize_clips(
                {
                    name: row
                    for name, row in per_clip.items()
                    if str(row.get("category", "all")) == category
                }
            )
            for category in categories
        }
    summary["mean_body_global_error"] = summary["body_global_error"]
    summary["mean_body_local_error"] = summary["body_local_error"]
    summary["mean_joint_error"] = summary["joint_error"]
    return summary


def _mean(values: Any) -> float:
    materialized = [float(value) for value in values]
    return math.fsum(materialized) / len(materialized)


def _weighted_return(rows: Sequence[Mapping[str, Any]]) -> float:
    returns = [float(row["normalized_return"]) * int(row["full_steps"]) for row in rows]
    return math.fsum(returns) / sum(int(row["full_steps"]) for row in rows)


def combine_results(
    results: Sequence[Mapping[str, Any]],
    *,
    profile: str | None = None,
) -> dict[str, Any]:
    """Combine variants or dataset subsets, qualifying clip names to avoid collisions."""
    if not results:
        raise ValueError("at least one evaluation result is required")
    qualify = len(results) > 1
    per_clip: dict[str, dict[str, Any]] = {}
    for result in results:
        variant = int(result["variant"])
        for name, value in result["per_clip"].items():
            key = f"{name}@variant{variant}" if qualify else name
            if key in per_clip:
                raise ValueError(f"duplicate clip result: {key}")
            per_clip[key] = dict(value)
    combined = summarize_clips(per_clip)
    combined.update(
        {
            "per_clip": per_clip,
            "checkpoints": [str(result["checkpoint"]) for result in results],
            "variants": [int(result["variant"]) for result in results],
            "schedules": [str(result["schedule"]) for result in results],
            "eval_seeds": [int(result["eval_seed"]) for result in results],
            "elapsed_seconds": math.fsum(float(result["elapsed_seconds"]) for result in results),
        }
    )
    if len(results) == 1:
        result = results[0]
        combined.update(
            {
                "checkpoint": str(result["checkpoint"]),
                "variant": int(result["variant"]),
                "schedule": str(result["schedule"]),
                "eval_seed": int(result["eval_seed"]),
            }
        )
    if profile is not None:
        validate_profile(combined, profile)
    return combined


def validate_profile(result: Mapping[str, Any], profile: str) -> None:
    """Check the two official evaluation sizes; never pad or invent missing clips."""
    if profile == "main":
        if int(result["clips_with_obstacles"]) != MAIN_CLIP_COUNT:
            raise ValueError(
                f"main evaluation needs 185 obstacle clips, got {result['clips_with_obstacles']}"
            )
        if int(result["num_clips"]) not in (MAIN_CLIP_COUNT, 296):
            raise ValueError("main evaluation needs the 185-clip subset or all 296 held-out clips")
        categories = result.get("categories")
        if categories is not None:
            expected = {"single": 83, "courses": 102}
            actual = {
                name: categories.get(name, {}).get("clips_with_obstacles") for name in expected
            }
            if actual != expected:
                raise ValueError(f"main evaluation needs single=83 and courses=102, got {actual}")
    elif profile == "php20":
        if int(result["clips_with_obstacles"]) != 2 * PHP20_CLIP_COUNT:
            raise ValueError(
                "PHP20 evaluation needs 40 obstacle clip/variant runs, "
                f"got {result['clips_with_obstacles']}"
            )
        if int(result["num_clips"]) not in (2 * PHP20_CLIP_COUNT, 60):
            raise ValueError("PHP20 evaluation needs the 40-run subset or all 60 held-out runs")
        if sorted(result["variants"]) != list(VARIANTS):
            raise ValueError("PHP20 evaluation needs variants 8 and 9")
        if any(int(row["obstacles"]) < 0 for row in result["per_clip"].values()):
            raise ValueError("invalid obstacle count")
    else:
        raise ValueError(f"unknown visual evaluation profile: {profile}")


def summarize(
    scores: str | os.PathLike[str],
    *,
    final_snapshots: int = FINAL_SNAPSHOTS,
    schedules: Sequence[str] = SCHEDULES,
) -> dict[str, Any]:
    """Average both schedules per snapshot, then average the last four snapshots.

    Missing schedules stay ``None`` and make the affected mean unavailable. In
    particular, a clock-only run is never silently promoted to a two-schedule
    score.
    """
    if final_snapshots < 1:
        raise ValueError("final_snapshots must be positive")
    if not schedules or len(set(schedules)) != len(schedules):
        raise ValueError("schedules must be non-empty and unique")
    rows: dict[int, dict[str, Any]] = {}
    for path in Path(scores).glob("it*_*.json"):
        iteration_text, schedule = path.stem.removeprefix("it").split("_", 1)
        if schedule not in schedules:
            continue
        iteration = int(iteration_text)
        score_row = rows.setdefault(iteration, {"checkpoint": {}})
        if schedule in score_row:
            raise ValueError(f"duplicate {schedule} score for iteration {iteration}")
        result = json.loads(path.read_text(encoding="utf-8"))
        if HEADLINE not in result:
            raise ValueError(f"{path} has no {HEADLINE}")
        value = float(result[HEADLINE])
        if not math.isfinite(value):
            raise ValueError(f"{path} has a non-finite {HEADLINE}")
        score_row[schedule] = value
        score_row["checkpoint"][schedule] = str(result.get("checkpoint", ""))

    table = []
    for iteration in sorted(rows):
        source = rows[iteration]
        row: dict[str, Any] = {
            "iteration": iteration,
            "checkpoint": source["checkpoint"],
        }
        for schedule in schedules:
            row[schedule] = source.get(schedule)
        present = [row[schedule] for schedule in schedules if row[schedule] is not None]
        complete = len(present) == len(schedules)
        row["complete"] = complete
        row["missing_schedules"] = [name for name in schedules if row[name] is None]
        row["mean"] = math.fsum(present) / len(present) if complete else None
        table.append(row)

    final_rows = table[-final_snapshots:]
    final = (
        math.fsum(float(row["mean"]) for row in final_rows) / len(final_rows)
        if final_rows and all(row["complete"] for row in final_rows)
        else None
    )
    return {
        "score": HEADLINE,
        "schedules": list(schedules),
        "snapshots": table,
        "final": final,
        "final_over": [row["iteration"] for row in final_rows],
        "final_snapshot_count": len(final_rows),
        "final_complete": final is not None,
    }


def _reference_route(
    motion: Any,
    clips: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    starts = motion.clip_start[clips]
    lengths = motion.clip_len[clips]
    ends = motion.clip_end[clips]
    steps = torch.arange(int(lengths.max()), device=starts.device)
    frames = torch.minimum(starts[:, None] + steps, ends[:, None])
    rotation = motion.root_R[frames]
    heading = torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])
    return motion.root_p[frames][..., :2], heading, lengths


def _reference_paths(
    motion: Any,
    clips: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    path, _, lengths = _reference_route(motion, clips)
    return path, lengths


def _crossings(
    motion: Any,
    clips: torch.Tensor,
    variant: int,
    cfg: CrossingCfg,
) -> Crossings:
    path, lengths = _reference_paths(motion, clips)
    variants = torch.full_like(clips, variant)
    boxes = motion.terrain_for(clips, variants)
    gap = round(cfg.gap / 0.02)
    return Crossings(find_obstacles(path, lengths, boxes, gap), boxes, cfg.beyond)


def _progress_commander(
    motion: Any,
    clips: torch.Tensor,
    variant: int,
    crossing_cfg: CrossingCfg,
    commander_cfg: CommanderCfg,
    step_dt: float,
) -> tuple[Commander, Crossings]:
    path, heading, lengths = _reference_route(motion, clips)
    variants = torch.full_like(clips, variant)
    boxes = motion.terrain_for(clips, variants)
    gap = round(crossing_cfg.gap / 0.02)
    obstacles = find_obstacles(path, lengths, boxes, gap)
    starts = motion.clip_start[clips]
    ends = motion.clip_end[clips]
    steps = torch.arange(path.shape[1], device=clips.device)
    frames = torch.minimum(starts[:, None] + steps, ends[:, None])
    commands = motion.command[frames].argmax(dim=-1)
    commander = Commander(commander_cfg, step_dt, clips.device)
    commander.reset(path, heading, commands, lengths, obstacles)
    return commander, Crossings(obstacles, boxes, crossing_cfg.beyond)


def _tracking_errors(mdp: Any, record: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    state = mdp.codec.unflatten(record["s"])
    frames = record["f"]
    position, rotation, _, _, joint_pos, _ = state
    reference_p, reference_R, _, _, reference_q, _ = mdp.motion.ref_state(frames)
    body_p = mdp.kin.forward(*state)[0]
    reference_body_p = mdp.motion.body_state(frames)[0]
    delta_rotation = yaw_mat(matmul(rotation, reference_R.transpose(-1, -2)))
    anchor = torch.cat((position[..., :2], reference_p[..., 2:3]), dim=-1)
    local_reference = anchor.unsqueeze(-2) + matvec(
        delta_rotation.unsqueeze(-3), reference_body_p - reference_p.unsqueeze(-2)
    )
    return {
        "body_global_error": (body_p - reference_body_p).norm(dim=-1).mean(dim=-1),
        "body_local_error": (body_p - local_reference).norm(dim=-1).mean(dim=-1),
        "joint_error": (joint_pos - reference_q).abs().mean(dim=-1),
    }


def _lost(mdp: Any, record: Mapping[str, torch.Tensor]) -> torch.Tensor:
    state = mdp.codec.unflatten(record["s"])
    reference = mdp.motion.ref_state(record["f"])
    height = (reference[0][..., 2] - state[0][..., 2]).abs()
    tilt = (reference[1][..., 2, 2] - state[1][..., 2, 2]).abs()
    return (height > mdp.cfg.term_height) | (tilt > mdp.cfg.term_tilt)


def _make_runner(
    env: Any, checkpoint: dict, policy_device: str | torch.device
) -> VisionActorRunner:
    from unisupermimic_g1.evaluate import check_task_contract, load_policy

    mdp = env.supermimic_mdp
    if tuple(mdp.depth_lag) != (3, 4) or float(mdp.motion_share) != 0.0:
        raise ValueError("vision evaluation requires depth_lag=(3, 4) and motion_share=0")
    policy = load_policy(env, checkpoint, policy_device)
    check_task_contract(env, checkpoint, policy)
    if not hasattr(policy, "set_slot_mix"):
        raise TypeError("SuperVisualMimic evaluation requires the visual dual-encoder actor")
    getattr(policy, "set_slot_mix")({"vision": 1.0})
    return VisionActorRunner(policy, env.supermimic_mdp, env.num_envs, device=policy_device)


@torch.inference_mode()
def evaluate(
    env: Any,
    checkpoint: dict,
    *,
    checkpoint_path: str | os.PathLike[str] = "",
    variant: int = 8,
    schedule: str = "clock",
    eval_seed: int = 0,
    policy_device: str | torch.device | None = None,
    crossing: CrossingCfg | None = None,
    commander: CommanderCfg | None = None,
    category: str | None = None,
) -> dict[str, Any]:
    """Evaluate every motion once per schedule, in fixed-size independent rollouts."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be 8 or 9, got {variant}")
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
    mdp = env.supermimic_mdp
    motion = mdp.motion
    num_clips = len(motion.names)
    if not 0 < env.num_envs <= num_clips:
        raise ValueError("evaluation environment count must be in [1, clip count]")
    device = torch.device(env.device)
    policy_device = device if policy_device is None else policy_device
    runner = _make_runner(env, checkpoint, policy_device)
    crossing_cfg = CrossingCfg() if crossing is None else crossing
    commander_cfg = CommanderCfg() if commander is None else commander
    if commander_cfg.time_limit <= 0.0 or not math.isfinite(commander_cfg.time_limit):
        raise ValueError("commander time_limit must be positive and finite")
    started = time.monotonic()
    torch.manual_seed(eval_seed)

    returns = torch.zeros(num_clips, device=device)
    steps = torch.zeros(num_clips, dtype=torch.long, device=device)
    lost = torch.zeros(num_clips, dtype=torch.bool, device=device)
    finished = torch.zeros(num_clips, dtype=torch.bool, device=device)
    obstacles = torch.zeros(num_clips, dtype=torch.long, device=device)
    crossed = torch.zeros(num_clips, dtype=torch.long, device=device)
    crossed_mask = torch.zeros(num_clips, dtype=torch.long, device=device)
    error_sums = {
        name: torch.zeros(num_clips, device=device)
        for name in ("body_global_error", "body_local_error", "joint_error")
    }
    elapsed = torch.zeros(num_clips, device=device)
    max_step_reward = float(getattr(mdp, "max_step_reward", 0.1))

    for batch, lo in enumerate(range(0, num_clips, env.num_envs)):
        clip_ids = torch.arange(lo, min(lo + env.num_envs, num_clips), device=device)
        count = clip_ids.numel()
        slots = torch.cat((clip_ids, clip_ids[:1].expand(env.num_envs - count)))
        real = torch.arange(env.num_envs, device=device) < count
        if batch == 0:
            env.reset(seed=eval_seed)
        _, info = env.reset_to_frames(motion.clip_start[slots].clone())
        current = info[STATE_KEY]
        runner.restart(current)
        progress: Commander | None = None
        command = None
        if schedule == "commander":
            progress, crossings = _progress_commander(
                motion,
                slots,
                variant,
                crossing_cfg,
                commander_cfg,
                float(env.step_dt),
            )
            command = env.command_manager.get_term("motion")
            limits = (motion.clip_len[slots] * commander_cfg.time_limit).ceil().long()
        else:
            crossings = _crossings(motion, slots, variant, crossing_cfg)
            limits = motion.clip_len[slots]
        done = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
        batch_finished = torch.zeros_like(done)
        local_steps = torch.zeros(env.num_envs, dtype=torch.long, device=device)
        batch_started = time.monotonic()
        step_count = 0

        while not bool(done[:count].all()):
            step_count += 1
            if step_count % 100 == 0:
                print(
                    f"[visual-eval] clips {lo}:{lo + count} step {step_count} "
                    f"local={int(local_steps.max())}/{int(limits.max())} "
                    f"done={int(done[:count].sum())}/{count}",
                    flush=True,
                )
            active = ~done
            scored = active & real
            active_clips = slots[scored]
            state = mdp.codec.unflatten(current["s"])
            route_end = torch.zeros_like(done)
            if progress is not None:
                rotation = state[1]
                yaw = torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])
                frame, direction = progress(state[0][..., :2], yaw)
                frames = torch.where(active, motion.clip_start[slots] + frame, current["f"])
                assert command is not None
                command.f.copy_(frames)
                current = {**current, "f": frames}
                held = torch.nn.functional.one_hot(direction, VISION_COMMAND_DIM)
                runner.set_direction(held.to(dtype=current["s"].dtype))
                route_end = frame >= progress.last
            errors = _tracking_errors(mdp, current)
            final_lost = _lost(mdp, current)
            lost[active_clips] = final_lost[scored]
            for name, values in errors.items():
                error_sums[name][active_clips] += values[scored]
            crossings.update(state[0][..., :2], active)
            action = runner.act(current)
            next_state = env.step(action.to(device))
            transition = next_state.info[TRANSITION_KEY]
            returns[active_clips] += transition["r"][scored]
            steps[active_clips] += 1
            local_steps += active
            ended = active & transition["done"].bool()
            if progress is None:
                minimum = (motion.clip_len[slots] - 1).clamp(min=1)
                if bool((ended & (local_steps < minimum) & real).any()):
                    raise RuntimeError(
                        "visual evaluation env terminated before the reference clip ended"
                    )
            elif bool((ended & ~route_end & real).any()):
                raise RuntimeError(
                    "commander evaluation env terminated before the robot reached the route end"
                )
            batch_finished |= ended & route_end
            current = next_state.info[STATE_KEY]
            done |= ended | (local_steps >= limits)

        if schedule == "clock":
            if not bool((steps[clip_ids] == motion.clip_len[clip_ids]).all()):
                raise RuntimeError(
                    "every clock evaluation clip must run for exactly its full frame count"
                )
            finished[clip_ids] = True
        else:
            if not bool(((steps[clip_ids] > 0) & (steps[clip_ids] <= limits[:count])).all()):
                raise RuntimeError("commander evaluation exceeded its per-clip time limit")
            finished[clip_ids] = batch_finished[:count]
        obstacles[clip_ids] = crossings.count[:count]
        crossed[clip_ids] = crossings.crossed[:count]
        crossed_mask[clip_ids] = crossings.crossed_mask[:count]
        elapsed[clip_ids] = time.monotonic() - batch_started

    total_elapsed = time.monotonic() - started
    normalized = returns / (motion.clip_len.to(device) * max_step_reward)
    success = headline_success(obstacles, crossed, lost)
    names = motion.names
    checkpoint_text = os.fspath(checkpoint_path)
    per_clip = {}
    for index, name in enumerate(names):
        row: dict[str, Any] = {
            "success": bool(success[index]),
            "normalized_return": float(normalized[index]),
            "body_global_error": float(
                error_sums["body_global_error"][index] / steps[index].clamp(min=1)
            ),
            "body_local_error": float(
                error_sums["body_local_error"][index] / steps[index].clamp(min=1)
            ),
            "joint_error": float(error_sums["joint_error"][index] / steps[index].clamp(min=1)),
            "elapsed_seconds": float(elapsed[index]),
            "eval_seed": eval_seed,
            "checkpoint": checkpoint_text,
            "variant": variant,
            "schedule": schedule,
            "obstacles": int(obstacles[index]),
            "crossed": int(crossed[index]),
            "crossed_mask": int(crossed_mask[index]),
            "lost": bool(lost[index]),
            "finished": bool(finished[index]),
            "steps": int(steps[index]),
            "full_steps": int(motion.clip_len[index]),
        }
        if category is not None:
            row["category"] = category
        else:
            count = int(obstacles[index])
            row["category"] = "open" if count == 0 else "single" if count == 1 else "courses"
        per_clip[name] = row
    result = summarize_clips(per_clip)
    result.update(
        {
            "per_clip": per_clip,
            "checkpoint": checkpoint_text,
            "variant": variant,
            "schedule": schedule,
            "eval_seed": eval_seed,
            "elapsed_seconds": total_elapsed,
            "time_limit": commander_cfg.time_limit if schedule == "commander" else 1.0,
            "unfinished": int((~finished).sum()) if schedule == "commander" else 0,
            "interface": "vision",
            "reference_goal": False,
            "nominal_proprio": True,
            "nominal_domain_randomization": True,
            "depth_noise": True,
            "depth_lag": [3, 4],
            "full_clip": True,
            "disabled_terminations": ["height", "tilt", "far"],
            "crossing": {"gap": crossing_cfg.gap, "beyond": crossing_cfg.beyond},
        }
    )
    return result


def write_json(path: str | os.PathLike[str], result: Mapping[str, Any]) -> None:
    """Atomically write one score JSON, including its summary and every clip."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, prefix=f".{output.name}.", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(result, stream, indent=1)
            stream.write("\n")
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def full_clip_end(env: Any, command_name: str = "motion") -> torch.Tensor:
    """End after the action at the inclusive last reference frame, not one frame earlier."""
    command = env.command_manager.get_term(command_name)
    clip_end = command.motion.clip_end[command.motion.clip_id[command.f]]
    return command.f >= clip_end


def full_clip_reward(env: Any, command_name: str = "motion") -> torch.Tensor:
    """Score the landing state against the next frame, clamped at the inclusive clip end."""
    command = env.command_manager.get_term(command_name)
    clip_end = command.motion.clip_end[command.motion.clip_id[command.f]]
    frames = torch.minimum(command.f + 1, clip_end)
    return command.mdp.reward(
        command.state(),
        {"f": frames},
        env.action_manager.action,
        command.a_prev,
    )


def make_eval_env(
    run_dir: str | os.PathLike[str],
    *,
    motion_file: str | os.PathLike[str],
    variant: int,
    num_envs: int | None = None,
    backend: str = "mjwarp",
    eval_seed: int = 0,
) -> Any:
    """Build the nominal, full-clip, vision-only held-out evaluation environment."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be 8 or 9, got {variant}")
    if backend != "mjwarp":
        raise ValueError("SuperVisualMimic evaluation currently requires the mjwarp backend")
    from hydra import compose, initialize_config_dir
    from unilab.base.config_adapter import create_env
    from unilab.base.process_device import configure_backend_process_device
    from unilab.training import ensure_registries
    from unilab.utils.device import get_default_device

    import unisupermimic_g1
    from unisupermimic_g1.scripts.train_supermimic import _motion_count, build_env_override
    from unisupermimic_g1.sim2sim import read_contract_snapshot, restore_contract

    config_dir = Path(unisupermimic_g1.__file__).resolve().parent / "conf" / "supermimic"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="visual_parkour", overrides=[])
    ensure_registries()
    run_dir = Path(run_dir)
    if (run_dir / "run_config.json").is_file():
        restore_contract(cfg, read_contract_snapshot(run_dir))
    motion = Path(motion_file).expanduser().resolve()
    cfg.env.commands.motion.motion_files = [str(motion)]
    cfg.env.commands.motion.variants = [variant]
    cfg.env.commands.motion.motion_share = 0.0
    cfg.env.commands.motion.depth_noise = True
    cfg.env.commands.motion.depth_lag = [3, 4]
    OmegaConf.set_struct(cfg, False)
    cfg.env.terminations.pop("hard", None)
    cfg.env.terminations.pop("timeout", None)
    cfg.env.terminations.clip_end.func = "unisupermimic_g1.visual.evaluate.full_clip_end"
    cfg.reward.tracking.func = "unisupermimic_g1.visual.evaluate.full_clip_reward"
    cfg.env.seed = eval_seed
    clip_count = _motion_count(cfg)
    if num_envs is None:
        num_envs = min(clip_count, 256)
    if (
        isinstance(num_envs, bool)
        or not isinstance(num_envs, int)
        or not 0 < num_envs <= clip_count
    ):
        raise ValueError(f"num_envs must be in [1, {clip_count}], got {num_envs!r}")
    device = get_default_device()
    bound_device = configure_backend_process_device(str(cfg.training.sim_backend), device)
    if bound_device is not None:
        device = bound_device
    return create_env(
        cfg,
        num_envs=num_envs,
        env_cfg_override=build_env_override(cfg, eval_mode=True, learner_device=device),
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--motion-file", type=Path)
    parser.add_argument("--variant", type=int, choices=VARIANTS, default=8)
    parser.add_argument(
        "--schedule",
        choices=SCHEDULES,
        help="rollout schedule, or the sole schedule to average with --score-dir",
    )
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--backend", default="mjwarp")
    parser.add_argument("--policy-device", default="auto")
    parser.add_argument("--category", choices=("single", "courses", "php20"))
    parser.add_argument("--score-dir", type=Path, help="aggregate existing itN_schedule.json files")
    parser.add_argument("--combine", type=Path, nargs="+", help="combine clip-result JSON files")
    parser.add_argument("--profile", choices=("main", "php20"))
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.score_dir is not None:
        schedules = SCHEDULES if args.schedule is None else (args.schedule,)
        result = summarize(args.score_dir, schedules=schedules)
        if args.output is not None:
            write_json(args.output, result)
        print(json.dumps(result, indent=1))
        return
    if args.combine is not None:
        results = [json.loads(path.read_text(encoding="utf-8")) for path in args.combine]
        result = combine_results(results, profile=args.profile)
        if args.output is not None:
            write_json(args.output, result)
        print(
            json.dumps({key: value for key, value in result.items() if key != "per_clip"}, indent=1)
        )
        return
    if args.checkpoint is None or args.motion_file is None or args.output is None:
        raise SystemExit("--checkpoint, --motion-file, and --output are required for evaluation")
    env = make_eval_env(
        args.checkpoint.parent,
        motion_file=args.motion_file,
        variant=args.variant,
        num_envs=args.num_envs,
        backend=args.backend,
        eval_seed=args.eval_seed,
    )
    try:
        device = torch.device(env.device)
        policy_device = device if args.policy_device == "auto" else torch.device(args.policy_device)
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        result = evaluate(
            env,
            checkpoint,
            checkpoint_path=args.checkpoint,
            variant=args.variant,
            schedule="clock" if args.schedule is None else args.schedule,
            eval_seed=args.eval_seed,
            policy_device=policy_device,
            category=args.category,
        )
        write_json(args.output, result)
        print(
            json.dumps({key: value for key, value in result.items() if key != "per_clip"}, indent=1)
        )
    finally:
        with torch.inference_mode():
            env.close()
            env.backend.close()


__all__ = [
    "FINAL_SNAPSHOTS",
    "HEADLINE",
    "SCHEDULES",
    "CommanderCfg",
    "VisionActorRunner",
    "combine_results",
    "evaluate",
    "headline_success",
    "main",
    "make_eval_env",
    "summarize",
    "summarize_clips",
    "validate_profile",
    "write_json",
]


if __name__ == "__main__":
    main()
