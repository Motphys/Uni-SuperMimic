"""Official PHP5/Parkour16 clock-mode rollout and crossing aggregation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike
from typing import Any, Protocol, cast

import numpy as np
import torch
import torch.nn as nn

from unisupermimic import ActorRunner, ObservationHistory
from unisupermimic.contracts import (
    STATE_KEY,
    TRANSITION_KEY,
    aux_specs,
    mdp_dynamics_action,
)
from unisupermimic.contracts.geometry import quat_to_mat

from ..terrain.crossing import Crossings, Obstacles, find_obstacles
from .commander import Commander, CommanderCfg
from .score import crossed_all_on_feet

OFFICIAL_VARIANT = 8
CROSSING_GAP_SECONDS = 0.5
CROSSING_BEYOND_METRES = 0.5
GOAL_RADIUS_METRES = 0.5


class CommanderUnsupportedError(RuntimeError):
    """Raised when commander evaluation cannot satisfy the official contract."""


class EvaluationPolicy(Protocol):
    """Deterministic policy interface used by the rollout."""

    def restart(self, record: Mapping[str, torch.Tensor]) -> None: ...

    def act(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor: ...


class CommanderEvaluationPolicy(EvaluationPolicy, Protocol):
    """Evaluation policy that also owns commander route progress."""

    route_frame: torch.Tensor

    def configure(
        self,
        path: torch.Tensor,
        heading: torch.Tensor,
        commands: torch.Tensor,
        lengths: torch.Tensor,
        obstacles: Obstacles,
        starts: torch.Tensor,
    ) -> None: ...


class VisualActorRunner(ActorRunner):
    """Actor runner that retains the exact depth goal used for its last action."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.last_goal: torch.Tensor | None = None
        super().__init__(*args, **kwargs)

    def _goal(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor | None:
        goal = super()._goal(record)
        self.last_goal = None if goal is None else goal.detach()
        return goal


def camera_rgb_from_policy(policy: Any, env_index: int = 0) -> np.ndarray | None:
    """Convert the last policy depth goal to an RGB image for playback output."""
    goal = getattr(policy, "last_goal", None)
    mdp = getattr(policy, "mdp", None)
    depth = getattr(mdp, "depth", None)
    config = getattr(depth, "config", None)
    if not isinstance(goal, torch.Tensor) or config is None:
        return None
    if not 0 <= env_index < goal.shape[0]:
        raise IndexError(f"env_index must be in [0, {goal.shape[0] - 1}]")

    pixels = int(depth.num_pixels)
    start = int(goal.shape[-1]) - 15 - pixels
    if start < 0:
        raise ValueError("visual policy goal does not contain a depth image")
    image = goal[env_index, start : start + pixels]
    if image.numel() != int(config.height) * int(config.width):
        raise ValueError("visual policy depth image does not match its configured shape")
    grayscale = (
        image.reshape(int(config.height), int(config.width))
        .detach()
        .to(device="cpu", dtype=torch.float32)
        .add(0.5)
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .numpy()
    )
    return np.repeat(grayscale[..., None], 3, axis=-1)


class CommanderActorRunner:
    """Run the vision actor with official robot-progress commands and reference."""

    def __init__(
        self,
        actor: nn.Module,
        mdp: Any,
        command: Any,
        num_envs: int,
        *,
        cfg: CommanderCfg,
        device: str | torch.device,
        action_clip: float | None,
        step_dt: float = 0.02,
    ) -> None:
        self.actor = actor
        self.mdp = mdp
        self.command = command
        self.device = torch.device(device)
        self.action_clip = action_clip
        self.history = ObservationHistory(num_envs, mdp.history_length, mdp.obs_dim, self.device)
        self._aux_names = tuple(aux_specs(mdp))
        self.commander = Commander(cfg, step_dt, self.device)
        self.starts = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.route_frame = torch.zeros_like(self.starts)
        self.command_index = torch.zeros_like(self.starts)
        self.last_goal: torch.Tensor | None = None

    def configure(
        self,
        path: torch.Tensor,
        heading: torch.Tensor,
        commands: torch.Tensor,
        lengths: torch.Tensor,
        obstacles: Obstacles,
        starts: torch.Tensor,
    ) -> None:
        """Bind one chunk's padded routes before its public clip-first reset."""
        self.commander.reset(path, heading, commands, lengths, obstacles)
        self.starts.copy_(starts)
        self.route_frame.zero_()
        self.command_index.copy_(commands[:, 0])

    def _aux(self, record: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {name: record[name] for name in self._aux_names}

    def _observation(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor:
        state = self.mdp.codec.unflatten(record["s"])
        return self.mdp.observe(
            state, record.get("a_prev"), record.get("xi"), self._aux(record)
        ).to(self.device)

    def restart(self, record: Mapping[str, torch.Tensor]) -> None:
        self.command.set_evaluation_frames(self.starts)
        patched = {**record, "f": self.starts}
        self.history.fill_(self._observation(patched))

    def act(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor:
        state = self.mdp.codec.unflatten(record["s"])
        rotation = state[1]
        yaw = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
        frame, index = self.commander(state[0][:, :2], yaw)
        self.route_frame.copy_(frame)
        self.command_index.copy_(index)
        # The environment evaluates reward/termination at ``f + 1``. Keep the
        # pre-step frame below the clip terminal even when Commander has already
        # reached its final route point, or the final clip indexes past the motion table.
        step_frame = torch.minimum(frame, (self.commander.last - 1).clamp(min=0))
        evaluation_frames = self.starts + step_frame
        self.command.set_evaluation_frames(evaluation_frames)
        record["f"].copy_(evaluation_frames)
        patched = {**record, "f": evaluation_frames}
        aux = self._aux(patched)
        history = self.history.push(self._observation(patched))
        goal = self.mdp.goal(state, aux)
        if goal is None or goal.shape[-1] < 15:
            raise ValueError("commander requires a visual goal ending in a 15D direction command")
        goal = goal.to(self.device).clone()
        goal[:, -15:] = torch.nn.functional.one_hot(index, 15).to(goal.dtype)
        self.last_goal = goal.detach()
        if getattr(self.actor, "uses_aux", False):
            actor_with_aux = cast(Any, self.actor)
            output = actor_with_aux(history, goal, aux)
        else:
            output = self.actor(history, goal)
        if self.action_clip is not None:
            output = output.clamp(-self.action_clip, self.action_clip)
        action, _ = mdp_dynamics_action(self.mdp, state, output, aux)
        return action


@dataclass(frozen=True)
class EvaluationData:
    """Public, tensor-only clip metadata needed by official scoring."""

    names: tuple[str, ...]
    starts: torch.Tensor
    lengths: torch.Tensor
    reference_position: torch.Tensor
    reference_rotation_zz: torch.Tensor
    reference_heading: torch.Tensor
    directions: torch.Tensor
    terrain_boxes: torch.Tensor
    control_dt: float = 0.02
    split: str = "test"

    def __post_init__(self) -> None:
        clip_count = len(self.names)
        if self.split != "test":
            raise ValueError(
                f"official evaluation requires the held-out test split, got {self.split!r}"
            )
        if self.starts.shape != (clip_count,) or self.lengths.shape != (clip_count,):
            raise ValueError("clip names, starts and lengths must align")
        if self.reference_position.ndim != 2 or self.reference_position.shape[-1] != 3:
            raise ValueError("reference_position must have shape (frames, 3)")
        frame_count = self.reference_position.shape[0]
        if self.reference_rotation_zz.shape != (frame_count,):
            raise ValueError("reference_rotation_zz must have shape (frames,)")
        if self.reference_heading.shape != (frame_count,):
            raise ValueError("reference_heading must have shape (frames,)")
        if self.directions.shape != (frame_count, 15):
            raise ValueError("directions must have shape (frames, 15)")
        if self.terrain_boxes.ndim != 4 or self.terrain_boxes.shape[0] != clip_count:
            raise ValueError("terrain_boxes must have shape (clips, variants, boxes, 10)")
        if self.terrain_boxes.shape[-1] != 10:
            raise ValueError("terrain boxes must use the official 10-value representation")
        if self.terrain_boxes.shape[1] <= OFFICIAL_VARIANT:
            raise ValueError(f"terrain data does not contain official variant {OFFICIAL_VARIANT}")
        if bool((self.lengths < 2).any()):
            raise ValueError("every evaluation clip must contain at least two frames")
        expected = torch.cumsum(torch.cat((self.starts.new_zeros(1), self.lengths[:-1])), dim=0)
        if not torch.equal(self.starts.cpu(), expected.cpu()):
            raise ValueError("evaluation clips must form a contiguous frame partition")


@dataclass
class _ChunkState:
    crossings: Crossings
    starts: torch.Tensor
    lengths: torch.Tensor
    active: torch.Tensor
    strayed: torch.Tensor
    lost: torch.Tensor
    finished: torch.Tensor
    failed: torch.Tensor
    returns: torch.Tensor
    transitions: torch.Tensor
    distance: torch.Tensor
    requested_frame: torch.Tensor
    end_reason: list[str]


def evaluation_data_from_env(env: Any) -> EvaluationData:
    """Read official clip metadata through the task's public command surface."""
    supplied = getattr(env, "parkour_evaluation_data", None)
    if supplied is not None:
        if not isinstance(supplied, EvaluationData):
            raise TypeError("env.parkour_evaluation_data must be EvaluationData")
        return supplied

    command = getattr(env, "visual_command", None)
    if command is None:
        raise TypeError("environment does not expose visual_command or parkour_evaluation_data")
    terrain_command = getattr(command, "terrain_command", None)
    motion = getattr(command, "motion", None)
    if terrain_command is None or motion is None:
        raise TypeError("visual_command does not expose terrain_command and motion metadata")
    if not bool(getattr(command, "eval_mode", False)):
        raise ValueError("official evaluation requires an environment built with eval_mode=True")
    if bool(getattr(command, "reset_noise", True)):
        raise ValueError("official evaluation requires exact clip-first resets without reset noise")
    dataset = terrain_command.dataset
    names = tuple(dataset.names or tuple(motion.names))
    root = dataset.root_state.float()
    rotations = quat_to_mat(root[:, 3:7])
    terrain_dir = getattr(command.cfg, "terrain_dir", "")
    split = "test" if str(terrain_dir).rstrip("/").split("/")[-1] == "test" else "unknown"
    return EvaluationData(
        names=names,
        starts=dataset.clip_starts,
        lengths=dataset.clip_lengths,
        reference_position=root[:, :3],
        reference_rotation_zz=rotations[:, 2, 2],
        reference_heading=torch.atan2(rotations[:, 1, 0], rotations[:, 0, 0]),
        directions=dataset.directions,
        terrain_boxes=dataset.terrain_boxes,
        control_dt=0.02,
        split=split,
    )


def _state_after_reset(env: Any, result: Any) -> Any:
    if hasattr(result, "info"):
        return result
    state = getattr(env, "state", None)
    if state is None:
        raise RuntimeError("environment reset did not publish a state")
    return state


def _reset_to_variant(
    env: Any,
    frames: torch.Tensor,
    clip_ids: torch.Tensor,
    *,
    variant_count: int,
    max_attempts: int = 64,
) -> Any:
    """Reset rows to exact frames and retry only rows not assigned variant 8."""
    device = torch.device(env.device)
    rows = torch.arange(env.num_envs, dtype=torch.long, device=device)
    result = env.reset_to_frames(frames.to(device), env_ids=rows)
    state = _state_after_reset(env, result)
    expected = clip_ids.to(device) * variant_count + OFFICIAL_VARIANT
    for _ in range(max_attempts):
        record = state.info[STATE_KEY]
        terrain_id = record.get("terrain_id")
        if terrain_id is None:
            raise ValueError("evaluation state must publish terrain_id to verify variant 8")
        wrong = terrain_id != expected
        wrong_rows = wrong.nonzero().flatten()
        if wrong_rows.numel() == 0:
            return state
        result = env.reset_to_frames(frames.to(device)[wrong_rows], env_ids=wrong_rows)
        state = _state_after_reset(env, result)
    raise RuntimeError("could not assign official terrain variant 8 after 64 public resets")


def _reference_frames(
    data: EvaluationData, clip_ids: torch.Tensor, device: torch.device
) -> torch.Tensor:
    starts = data.starts.to(device)[clip_ids]
    lengths = data.lengths.to(device)[clip_ids]
    offsets = torch.arange(int(lengths.max().item()), device=device)
    return starts[:, None] + torch.minimum(offsets, lengths[:, None] - 1)


def _reference_paths(
    data: EvaluationData, clip_ids: torch.Tensor, device: torch.device
) -> torch.Tensor:
    frames = _reference_frames(data, clip_ids, device)
    return data.reference_position.to(device)[frames, :2]


def _official_off_feet(
    mdp: Any,
    state: tuple[torch.Tensor, ...],
    frames: torch.Tensor,
) -> torch.Tensor:
    tracking = getattr(mdp, "tracking_mdp", None)
    if tracking is None:
        raise TypeError("official on-feet scoring requires the tracking MDP thresholds")
    motion = tracking.motion
    reference_position, reference_rotation = motion.ref_state(frames)[:2]
    height = (reference_position[..., 2] - state[0][..., 2]).abs()
    tilt = (reference_rotation[..., 2, 2] - state[1][..., 2, 2]).abs()
    return (height > float(tracking.cfg.term_height)) | (tilt > float(tracking.cfg.term_tilt))


def _new_chunk(
    data: EvaluationData,
    clip_ids: torch.Tensor,
    valid_count: int,
    device: torch.device,
) -> _ChunkState:
    starts = data.starts.to(device)[clip_ids]
    lengths = data.lengths.to(device)[clip_ids]
    paths = _reference_paths(data, clip_ids, device)
    boxes = data.terrain_boxes.to(device)[clip_ids, OFFICIAL_VARIANT]
    gap = round(CROSSING_GAP_SECONDS / data.control_dt)
    obstacles = find_obstacles(paths, lengths, boxes, gap)
    count = clip_ids.numel()
    active = torch.arange(count, device=device) < valid_count
    zeros = torch.zeros(count, dtype=torch.bool, device=device)
    return _ChunkState(
        crossings=Crossings(obstacles, boxes, CROSSING_BEYOND_METRES),
        starts=starts,
        lengths=lengths,
        active=active,
        strayed=zeros.clone(),
        lost=zeros.clone(),
        finished=zeros.clone(),
        failed=zeros.clone(),
        returns=torch.zeros(count, device=device),
        transitions=torch.zeros(count, dtype=torch.long, device=device),
        distance=torch.zeros(count, device=device),
        requested_frame=starts.clone(),
        end_reason=["not_started"] * count,
    )


def _record_positions(mdp: Any, record: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
    state: tuple[torch.Tensor, ...] = mdp.codec.unflatten(record["s"])
    return state


def _finalize_rows(
    chunk: _ChunkState,
    rows: torch.Tensor,
    off: torch.Tensor,
    positions: torch.Tensor,
    data: EvaluationData,
    clip_ids: torch.Tensor,
    requested: torch.Tensor,
    hard: torch.Tensor,
    env_done: torch.Tensor,
) -> None:
    if rows.numel() == 0:
        return
    last = chunk.starts + chunk.lengths - 1
    at_end = requested >= last
    reference_target = data.reference_position.to(positions.device)[requested, :2]
    distance = (positions[:, :2] - reference_target).norm(dim=-1)
    completed = at_end & ~off & (distance < GOAL_RADIUS_METRES)
    chunk.finished[rows] = at_end[rows]
    chunk.failed[rows] = ~completed[rows]
    chunk.distance[rows] = distance[rows]
    chunk.lost[rows] = off[rows]
    for row in rows.tolist():
        if bool(at_end[row]):
            chunk.end_reason[row] = "clip_end"
        elif bool(hard[row]):
            chunk.end_reason[row] = "hard_termination"
        elif bool(env_done[row]):
            chunk.end_reason[row] = "timeout"
        else:
            chunk.end_reason[row] = "requested_frame_limit"
    chunk.active[rows] = False


@torch.no_grad()
def _evaluate(
    env: Any,
    policy: EvaluationPolicy,
    *,
    data: EvaluationData | None,
    mode: str,
    commander_cfg: CommanderCfg | None = None,
    video_clip: str | None = None,
    video_output: str | PathLike[str] | None = None,
) -> dict[str, Any]:
    """Shared clock/commander rollout using each transition's pre-autoreset ``s1``."""
    data = evaluation_data_from_env(env) if data is None else data
    if (video_clip is None) != (video_output is None):
        raise ValueError("video_clip and video_output must be provided together")
    video_clip_id = None
    if video_clip is not None:
        if video_clip in data.names:
            video_clip_id = data.names.index(video_clip)
        else:
            try:
                video_clip_id = int(video_clip)
            except ValueError as exc:
                raise ValueError(
                    f"video clip {video_clip!r} is not a clip name or zero-based clip index"
                ) from exc
            if not 0 <= video_clip_id < len(data.names):
                raise ValueError(
                    f"video clip index must be in [0, {len(data.names) - 1}], got {video_clip_id}"
                )
    if data.split != "test":
        raise ValueError("official evaluation only accepts the held-out test split")
    if not hasattr(env, "reset_to_frames"):
        raise TypeError("official evaluation requires public reset_to_frames support")
    if mode == "commander":
        command = getattr(env, "visual_command", None)
        if command is None or not callable(getattr(command, "set_evaluation_frames", None)):
            raise CommanderUnsupportedError(
                "commander evaluation requires visual_command.set_evaluation_frames"
            )
        if not callable(getattr(policy, "configure", None)) or not hasattr(policy, "route_frame"):
            raise TypeError("commander evaluation policy must expose configure and route_frame")
        if commander_cfg is None:
            raise TypeError("commander evaluation requires CommanderCfg")
    mdp = env.supermimic_mdp
    device = torch.device(env.device)
    num_clips = len(data.names)
    num_envs = int(env.num_envs)
    if num_envs <= 0:
        raise ValueError("environment must contain at least one row")

    per_clip: dict[str, dict[str, Any]] = {}
    for lo in range(0, num_clips, num_envs):
        valid_count = min(num_envs, num_clips - lo)
        valid_ids = torch.arange(lo, lo + valid_count, dtype=torch.long, device=device)
        clip_ids = torch.cat((valid_ids, valid_ids[:1].expand(num_envs - valid_count)))
        chunk = _new_chunk(data, clip_ids, valid_count, device)
        if mode == "commander":
            commander_policy = cast(CommanderEvaluationPolicy, policy)
            frames = _reference_frames(data, clip_ids, device)
            commander_policy.configure(
                data.reference_position.to(device)[frames, :2],
                data.reference_heading.to(device)[frames],
                data.directions.to(device)[frames].argmax(dim=-1),
                chunk.lengths,
                chunk.crossings.obstacles,
                chunk.starts,
            )
        state = _reset_to_variant(
            env,
            chunk.starts,
            clip_ids,
            variant_count=data.terrain_boxes.shape[1],
        )
        record = state.info[STATE_KEY]
        if not torch.equal(record["f"].to(device), chunk.starts):
            raise RuntimeError("environment did not reset to the requested clip-first frames")
        video_row = None
        video_recorder = None
        if video_clip_id is not None and lo <= video_clip_id < lo + valid_count:
            from .video import ParkourClipVideoRecorder

            video_row = video_clip_id - lo
            video_recorder = ParkourClipVideoRecorder(
                env,
                data,
                clip_id=video_clip_id,
                env_index=video_row,
                output=cast(str | PathLike[str], video_output),
            )
        policy.restart(record)

        initial = _record_positions(mdp, record)
        initial_off = _official_off_feet(mdp, initial, chunk.starts)
        chunk.strayed |= chunk.active & initial_off
        chunk.lost.copy_(initial_off)
        chunk.crossings.update(initial[0][..., :2], chunk.active)

        limits = chunk.lengths - 1
        if commander_cfg is not None:
            limits = (chunk.lengths * commander_cfg.time_limit).ceil().long()
        max_transitions = int(limits.max().item())
        for _ in range(max_transitions):
            if not bool(chunk.active.any()):
                break
            current = state.info[STATE_KEY]
            expected = chunk.starts + chunk.transitions
            if mode == "clock":
                current_frames = current["f"].to(device)
                if not torch.equal(current_frames[chunk.active], expected[chunk.active]):
                    raise RuntimeError("active evaluation row left its requested clip/frame")
            actions = policy.act(current)
            if mode == "commander":
                commander_policy = cast(CommanderEvaluationPolicy, policy)
                expected = chunk.starts + torch.minimum(
                    commander_policy.route_frame, (chunk.lengths - 2).clamp(min=0)
                )
            state = env.step(actions)
            transition = state.info.get(TRANSITION_KEY)
            if transition is None:
                raise ValueError("environment step did not publish the pre-autoreset transition")
            transition_frames = transition.get("f")
            if transition_frames is None:
                raise ValueError("transition must publish the requested pre-step frame")
            transition_frames = transition_frames.to(device)
            if not torch.equal(transition_frames[chunk.active], expected[chunk.active]):
                raise RuntimeError("transition frame does not match the requested rollout frame")

            step_active = chunk.active.clone()
            if (
                video_recorder is not None
                and video_row is not None
                and bool(step_active[video_row])
            ):
                camera_image = camera_rgb_from_policy(policy, video_row)
                if camera_image is not None:
                    video_recorder.set_current_camera_image(camera_image)
            if (
                video_recorder is not None
                and video_row is not None
                and bool(step_active[video_row])
            ):
                video_recorder.append_transition(transition["s1"][video_row])
            landing = mdp.codec.unflatten(transition["s1"])
            requested = torch.minimum(transition_frames + 1, chunk.starts + chunk.lengths - 1)
            off = _official_off_feet(mdp, landing, requested)
            chunk.crossings.update(landing[0][..., :2], step_active)
            chunk.strayed |= step_active & off
            chunk.lost.copy_(torch.where(step_active, off, chunk.lost))
            chunk.returns += torch.where(step_active, transition["r"].to(device), 0.0)
            chunk.transitions += step_active
            chunk.requested_frame.copy_(torch.where(step_active, requested, chunk.requested_frame))

            env_done = transition["done"].to(device).bool()
            hard = transition.get("term", torch.zeros_like(env_done)).to(device).bool()
            reached = requested >= chunk.starts + chunk.lengths - 1
            expired = chunk.transitions >= limits
            ending = step_active & (env_done | reached | expired)
            rows = ending.nonzero().flatten()
            _finalize_rows(
                chunk,
                rows,
                off,
                landing[0],
                data,
                clip_ids,
                requested,
                hard,
                env_done,
            )
            if mode == "commander":
                for row in (
                    (ending & expired & ~reached & ~hard & ~env_done).nonzero().flatten().tolist()
                ):
                    chunk.end_reason[row] = "time_limit"

        if video_recorder is not None:
            video_recorder.render()

        remaining = chunk.active.nonzero().flatten()
        if remaining.numel():
            chunk.failed[remaining] = True
            chunk.end_reason = [
                "transition_limit" if index in remaining.tolist() else reason
                for index, reason in enumerate(chunk.end_reason)
            ]
            chunk.active[remaining] = False

        success = crossed_all_on_feet(
            chunk.crossings.crossed,
            chunk.crossings.count,
            ~chunk.lost,
        )
        for row, clip in enumerate(valid_ids.tolist()):
            name = data.names[clip]
            per_clip[name] = {
                "failed": bool(chunk.failed[row].item()),
                "finished": bool(chunk.finished[row].item()),
                "strayed": bool(chunk.strayed[row].item()),
                "lost": bool(chunk.lost[row].item()),
                "on_feet": bool((~chunk.lost[row]).item()),
                "end_reason": chunk.end_reason[row],
                "distance": float(chunk.distance[row].item()),
                "requested_frame": int(chunk.requested_frame[row].item()),
                "requested_clip_frame": int(
                    (chunk.requested_frame[row] - chunk.starts[row]).item()
                ),
                "first_frame": int(chunk.starts[row].item()),
                "last_frame": int((chunk.starts[row] + chunk.lengths[row] - 1).item()),
                "transitions": int(chunk.transitions[row].item()),
                "full_transitions": int((chunk.lengths[row] - 1).item()),
                "step_limit": int(limits[row].item()),
                "return": float(chunk.returns[row].item()),
                "obstacles": int(chunk.crossings.count[row].item()),
                "crossed": int(chunk.crossings.crossed[row].item()),
                "crossed_mask": int(chunk.crossings.crossed_mask[row].item()),
                "crossed_all": bool(
                    chunk.crossings.count[row].item() > 0
                    and chunk.crossings.crossed[row].item() == chunk.crossings.count[row].item()
                ),
                "crossed_all_on_feet": bool(success[row].item()),
            }

    obstacle_rows = [row for row in per_clip.values() if row["obstacles"] > 0]
    return {
        "mode": mode,
        "interface": "vision",
        "vision_policy_fraction": 1.0,
        "split": "test",
        "variant": OFFICIAL_VARIANT,
        "num_clips": num_clips,
        "clips_with_obstacles": len(obstacle_rows),
        "crossed_all": sum(row["crossed"] == row["obstacles"] for row in obstacle_rows),
        "crossed_all_on_feet": sum(row["crossed_all_on_feet"] for row in obstacle_rows),
        "failed": sum(row["failed"] for row in per_clip.values()),
        "lost": sum(row["lost"] for row in per_clip.values()),
        "unfinished": sum(not row["finished"] for row in per_clip.values()),
        "per_clip": per_clip,
    }


def evaluate_clock(
    env: Any,
    policy: EvaluationPolicy,
    *,
    data: EvaluationData | None = None,
    video_clip: str | None = None,
    video_output: str | PathLike[str] | None = None,
) -> dict[str, Any]:
    """Play every held-out clip once with its recorded clock commands."""
    return cast(
        dict[str, Any],
        _evaluate(
            env,
            policy,
            data=data,
            mode="clock",
            video_clip=video_clip,
            video_output=video_output,
        ),
    )


def evaluate_commander(
    env: Any,
    policy: CommanderEvaluationPolicy,
    *,
    cfg: CommanderCfg | None = None,
    data: EvaluationData | None = None,
    video_clip: str | None = None,
    video_output: str | PathLike[str] | None = None,
) -> dict[str, Any]:
    """Play every held-out clip with official robot-progress steering."""
    cfg = cfg or CommanderCfg()
    return cast(
        dict[str, Any],
        _evaluate(
            env,
            policy,
            data=data,
            mode="commander",
            commander_cfg=cfg,
            video_clip=video_clip,
            video_output=video_output,
        ),
    )


__all__ = [
    "CROSSING_BEYOND_METRES",
    "CROSSING_GAP_SECONDS",
    "CommanderActorRunner",
    "CommanderEvaluationPolicy",
    "CommanderUnsupportedError",
    "EvaluationData",
    "EvaluationPolicy",
    "GOAL_RADIUS_METRES",
    "OFFICIAL_VARIANT",
    "VisualActorRunner",
    "camera_rgb_from_policy",
    "evaluate_clock",
    "evaluate_commander",
    "evaluation_data_from_env",
]
