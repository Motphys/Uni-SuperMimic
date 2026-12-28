"""Interactive Viser playback for one official visual parkour test clip."""

from __future__ import annotations

import math
import tempfile
import threading
import time
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import torch

from unisupermimic.contracts import STATE_KEY, TRANSITION_KEY

from .commander import CommanderCfg
from .rollout import (
    OFFICIAL_VARIANT,
    CommanderActorRunner,
    EvaluationData,
    VisualActorRunner,
    _new_chunk,
    _reference_frames,
    _reset_to_variant,
    camera_rgb_from_policy,
    evaluation_data_from_env,
)


class _PlaybackEnvProxy:
    """Forward the environment contract with a clip-sized visual model."""

    def __init__(self, env: Any, model_path: Path) -> None:
        self._env = env
        self._model_path = str(model_path)

    def get_playback_model(self, env_index: int | None = None) -> str:
        del env_index
        return self._model_path

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)


class VisualParkourPlaybackSession:
    """One-clip clock or commander rollout for visual parkour playback."""

    def __init__(
        self,
        env: Any,
        playback_env: Any,
        data: EvaluationData,
        policy: Any,
        *,
        model_path: Path,
        clip_id: int,
        mode: str,
    ) -> None:
        if int(env.num_envs) != 1:
            raise ValueError("visual parkour Viser playback requires exactly one environment")
        if mode not in {"clock", "commander"}:
            raise ValueError("mode must be 'clock' or 'commander'")
        self._env = env
        self.env = playback_env
        self._data = data
        self._policy = policy
        self._model_path = model_path
        self._clip_id = clip_id
        self._requested_clip_id = clip_id
        self._clip_request_lock = threading.Lock()
        self._mode = mode
        self._device = torch.device(env.device)
        self._clip_ids = torch.tensor([clip_id], dtype=torch.long, device=self._device)
        self._chunk = _new_chunk(data, self._clip_ids, 1, self._device)
        self._current: dict[str, torch.Tensor] | None = None
        self._initial_snapshot: np.ndarray | None = None
        self._terminal_snapshot: np.ndarray | None = None
        self._camera_image: np.ndarray | None = None
        self._step_count = 0
        self._pending_reset = False
        self._scene_dirty = False

    def shift_clip(self, offset: int) -> str:
        """Queue a wrapped clip change from the Viser controls."""
        with self._clip_request_lock:
            self._requested_clip_id = (self._requested_clip_id + int(offset)) % len(
                self._data.names
            )
            return self._data.names[self._requested_clip_id]

    def _apply_clip_request(self) -> None:
        with self._clip_request_lock:
            clip_id = self._requested_clip_id
        if clip_id == self._clip_id:
            return
        self._clip_id = clip_id
        self._clip_ids = torch.tensor([clip_id], dtype=torch.long, device=self._device)
        self._chunk = _new_chunk(self._data, self._clip_ids, 1, self._device)
        _save_variant8_model(self._env, self._data, clip_id, self._model_path)
        self.reset()
        self._scene_dirty = True

    def refresh_playback_scene(self) -> bool:
        """Tell the Viser loop to rebuild static meshes after a clip switch."""
        dirty = self._scene_dirty
        self._scene_dirty = False
        return dirty

    @property
    def requested_clip_name(self) -> str:
        with self._clip_request_lock:
            return self._data.names[self._requested_clip_id]

    def _configure_policy(self) -> None:
        if self._mode != "commander":
            return
        frames = _reference_frames(self._data, self._clip_ids, self._device)
        self._policy.configure(
            self._data.reference_position.to(self._device)[frames, :2],
            self._data.reference_heading.to(self._device)[frames],
            self._data.directions.to(self._device)[frames].argmax(dim=-1),
            self._chunk.lengths,
            self._chunk.crossings.obstacles,
            self._chunk.starts,
        )

    def reset(self) -> dict[str, torch.Tensor]:
        """Reset the selected test clip to its official variant-8 first frame."""
        self._configure_policy()
        state = _reset_to_variant(
            self._env,
            self._chunk.starts,
            self._clip_ids,
            variant_count=self._data.terrain_boxes.shape[1],
        )
        self._current = state.info[STATE_KEY]
        if hasattr(self._policy, "last_goal"):
            self._policy.last_goal = None
        self._camera_image = None
        self._policy.restart(self._current)
        self._initial_snapshot = np.asarray(
            self._env.get_physics_state_snapshot(), dtype=np.float32
        )[0].copy()
        self._terminal_snapshot = None
        self._step_count = 0
        self._pending_reset = False
        return self._current

    def _snapshot_from_transition(self, state: Any) -> np.ndarray:
        if self._initial_snapshot is None:
            raise RuntimeError("playback must be reset before stepping")
        flattened = state.detach().to(device="cpu").numpy().astype(np.float32, copy=False)
        layout = self._env.get_physics_state_layout()
        num_joints = int(layout.nq) - 7
        if flattened.shape != (13 + 2 * num_joints,):
            raise ValueError("transition state does not match the floating-base G1 layout")
        snapshot = self._initial_snapshot.copy()
        qpos = np.concatenate((flattened[:7], flattened[13 : 13 + num_joints]))
        qvel = np.concatenate((flattened[7:13], flattened[13 + num_joints :]))
        qpos_start = 1
        qvel_start = qpos_start + int(layout.nq)
        snapshot[0] += self._step_count * float(self._data.control_dt)
        snapshot[qpos_start:qvel_start] = qpos
        snapshot[qvel_start : qvel_start + int(layout.nv)] = qvel
        return snapshot[None, :]

    @torch.inference_mode()
    def step_once(self) -> None:
        if self._pending_reset:
            self.reset()
        if self._current is None:
            raise RuntimeError("playback session must be reset before stepping")
        action = self._policy.act(self._current)
        self._camera_image = camera_rgb_from_policy(self._policy)
        state = self._env.step(action.to(self._device))
        transition = state.info[TRANSITION_KEY]
        self._current = state.info[STATE_KEY]
        self._step_count += 1

        done = bool(transition["done"][0].item())
        frame = int(transition["f"][0].item())
        last = int((self._chunk.starts[0] + self._chunk.lengths[0] - 1).item())
        requested = min(frame + 1, last)
        if self._mode == "commander":
            limit = math.ceil(float(self._chunk.lengths[0].item()) * CommanderCfg().time_limit)
        else:
            limit = int(self._chunk.lengths[0].item()) - 1
        reached_end = requested >= last
        expired = self._step_count >= limit
        self._pending_reset = done or reached_end or expired
        self._terminal_snapshot = (
            self._snapshot_from_transition(transition["s1"][0]) if done else None
        )

    def advance(self, controls: Any) -> bool:
        self._apply_clip_request()
        if not controls.consume_step_permission():
            return False
        self.step_once()
        return True

    def physics_state(self) -> np.ndarray:
        if self._terminal_snapshot is not None:
            return self._terminal_snapshot.copy()
        return self._env.get_physics_state_snapshot()

    @property
    def camera_image(self) -> np.ndarray | None:
        return self._camera_image

    @property
    def info(self) -> dict[str, Any]:
        state = getattr(self._env, "state", None)
        info = getattr(state, "info", None)
        return info if isinstance(info, dict) else {}


def _save_variant8_model(env: Any, data: EvaluationData, clip_id: int, path: Path) -> None:
    import mujoco

    source = env.get_playback_model(0)
    if isinstance(source, (str, PathLike)):
        source_path = Path(source)
        if source_path.suffix.lower() == ".mjb":
            model = mujoco.MjModel.from_binary_path(str(source_path))
        else:
            model = mujoco.MjModel.from_xml_path(str(source_path))
    else:
        source_copy = path.with_name("source.mjb")
        mujoco.mj_saveModel(source, str(source_copy))
        model = mujoco.MjModel.from_binary_path(str(source_copy))

    boxes = data.terrain_boxes[clip_id, OFFICIAL_VARIANT].detach().to("cpu").numpy()
    for slot, box in enumerate(boxes):
        name = f"parkour_box_{slot:02d}"
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom_id < 0:
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{name}/box")
        if geom_id < 0:
            raise ValueError(f"visual playback model has no geom for {name}")
        model.geom_size[geom_id, :3] = 0.5 * box[7:10]
    mujoco.mj_saveModel(model, str(path))


def _load_viser_model(env: Any) -> Any:
    import mujoco

    source = env.get_playback_model(0)
    if isinstance(source, mujoco.MjModel):
        return source
    if isinstance(source, (str, PathLike)):
        source_path = Path(source)
        if source_path.suffix.lower() == ".mjb":
            return mujoco.MjModel.from_binary_path(str(source_path))
        return mujoco.MjModel.from_xml_path(str(source_path))
    raise TypeError(f"unsupported Viser playback model type: {type(source)!r}")


def _run_visual_parkour_viser_session(
    session: VisualParkourPlaybackSession,
    *,
    port: int,
    display_mode: str,
    start_paused: bool,
    speed: float,
) -> None:
    import mujoco
    import viser
    from unilab.visualization.interactive_playback import PlaybackControls
    from unilab.visualization.playback_state import (
        PhysicsStateApplier,
        assert_physics_state_playback_supported,
    )
    from unilab.visualization.viser_scene import MujocoViserScene

    env = session.env
    assert_physics_state_playback_supported(env, entrypoint="unisupermimic-eval --viser")
    server = viser.ViserServer(port=int(port))

    with server.gui.add_folder("Clip Navigation", expand_by_default=True):
        clip_text = server.gui.add_text(
            "Clip", initial_value=session.requested_clip_name, disabled=True
        )
        previous_clip_button = server.gui.add_button("Previous Clip")
        next_clip_button = server.gui.add_button("Next Clip")

    depth_config = env.supermimic_mdp.depth.config
    camera_placeholder = np.zeros(
        (int(depth_config.height) * 3, int(depth_config.width) * 3, 3), dtype=np.uint8
    )
    with server.gui.add_folder("Camera", expand_by_default=True):
        camera_image_handle = server.gui.add_image(
            camera_placeholder,
            label="RayCamera depth",
            format="jpeg",
        )

    with server.gui.add_folder("Controls", expand_by_default=True):
        display_dropdown = server.gui.add_dropdown(
            "Display",
            options=("all", "single"),
            initial_value=display_mode if display_mode in {"all", "single"} else "single",
        )
        env_dropdown = server.gui.add_dropdown(
            "Environment", options=("env_0",), initial_value="env_0"
        )
        pause_button = server.gui.add_button("Pause / Resume")
        step_button = server.gui.add_button("Step")
        speed_slider = server.gui.add_slider("Speed", min=0.1, max=5.0, step=0.1, initial_value=1.0)

    controls = PlaybackControls(paused=bool(start_paused), speed=float(speed))
    speed_slider.value = controls.speed
    env_dropdown.disabled = str(display_dropdown.value) == "all"

    def _build_scene() -> dict[str, Any]:
        model = _load_viser_model(env)
        return {
            "model": model,
            "data": mujoco.MjData(model),
            "applier": PhysicsStateApplier(env, model, env_index=0),
            "scene": MujocoViserScene(server, model, name_prefix="/mujoco/single"),
        }

    @previous_clip_button.on_click
    def _on_previous_clip(event: Any) -> None:
        del event
        clip_text.value = session.shift_clip(-1)

    @next_clip_button.on_click
    def _on_next_clip(event: Any) -> None:
        del event
        clip_text.value = session.shift_clip(1)

    @pause_button.on_click
    def _on_pause_click(event: Any) -> None:
        del event
        controls.toggle_pause()

    @step_button.on_click
    def _on_step_click(event: Any) -> None:
        del event
        if not controls.paused:
            controls.pause()
        controls.request_single_step()

    @display_dropdown.on_update
    def _on_display_mode_update(event: Any) -> None:
        del event
        env_dropdown.disabled = str(display_dropdown.value) == "all"

    session.reset()
    scene_state = _build_scene()
    print(f"Server running at http://localhost:{server.get_port()}")
    print("Clip navigation buttons: Previous Clip / Next Clip")
    print("1 environment(s) loaded. Open browser to view.")
    print("Press Ctrl+C to quit.")

    try:
        with torch.inference_mode():
            while True:
                t0 = time.perf_counter()
                controls.set_speed(float(speed_slider.value))
                advanced = session.advance(controls)
                scene_dirty = session.refresh_playback_scene()
                if scene_dirty:
                    scene_state["scene"].close()
                    scene_state = _build_scene()
                    camera_image_handle.image = camera_placeholder
                if advanced and session.camera_image is not None:
                    camera_image_handle.image = np.repeat(
                        np.repeat(session.camera_image, 3, axis=0), 3, axis=1
                    )
                snapshot = session.physics_state()
                scene_state["applier"].apply(snapshot[0], scene_state["data"])
                scene_state["scene"].update(scene_state["data"])
                target_dt = controls.target_dt(float(env.cfg.ctrl_dt))
                elapsed = time.perf_counter() - t0
                if target_dt > elapsed:
                    time.sleep(target_dt - elapsed)
    except KeyboardInterrupt:
        print("\n[viser playback] Shutting down.")
    finally:
        scene_state["scene"].close()
        server.stop()


def run_visual_parkour_viser(
    env: Any,
    checkpoint: dict[str, Any],
    *,
    mode: str,
    clip: str,
    port: int = 8080,
    max_visible_envs: int = 1,
    display_mode: str = "single",
    render_spacing: float = 1.0,
    start_paused: bool = False,
    speed: float = 1.0,
) -> None:
    """Run Viser with a deployed visual actor on one held-out test clip."""
    from ..scripts.evaluate import build_deployed_actor

    del max_visible_envs, render_spacing

    data = evaluation_data_from_env(env)
    if clip in data.names:
        clip_id = data.names.index(clip)
    else:
        try:
            clip_id = int(clip)
        except ValueError as exc:
            raise ValueError(f"Viser clip {clip!r} is not a clip name or index") from exc
        if not 0 <= clip_id < len(data.names):
            raise ValueError(f"Viser clip index must be in [0, {len(data.names) - 1}]")

    actor = build_deployed_actor(env, checkpoint)
    action_clip = checkpoint["config"].get("action_clip")
    if mode == "clock":
        policy: Any = VisualActorRunner(
            actor,
            env.supermimic_mdp,
            env.num_envs,
            device=env.device,
            action_clip=action_clip,
        )
    elif mode == "commander":
        command = getattr(env, "visual_command", None)
        if command is None:
            raise TypeError("commander Viser playback requires env.visual_command")
        policy = CommanderActorRunner(
            actor,
            env.supermimic_mdp,
            command,
            env.num_envs,
            cfg=CommanderCfg(),
            device=env.device,
            action_clip=action_clip,
        )
    else:
        raise ValueError("mode must be 'clock' or 'commander'")

    with tempfile.TemporaryDirectory(prefix="unisupermimic-parkour-viser-") as temp_dir:
        model_path = Path(temp_dir) / "parkour_clip.mjb"
        _save_variant8_model(env, data, clip_id, model_path)
        playback_env = _PlaybackEnvProxy(env, model_path)
        session = VisualParkourPlaybackSession(
            env,
            playback_env,
            data,
            policy,
            model_path=model_path,
            clip_id=clip_id,
            mode=mode,
        )
        _run_visual_parkour_viser_session(
            session,
            port=port,
            display_mode=display_mode,
            start_paused=start_paused,
            speed=speed,
        )


__all__ = ["VisualParkourPlaybackSession", "run_visual_parkour_viser"]
