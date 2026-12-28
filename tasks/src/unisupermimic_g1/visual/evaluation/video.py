"""Offline video recording for one official visual parkour rollout."""

from __future__ import annotations

import tempfile
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from .rollout import OFFICIAL_VARIANT, EvaluationData


class ParkourClipVideoRecorder:
    """Collect pre-autoreset states for one clip and render them to MP4."""

    def __init__(
        self,
        env: Any,
        data: EvaluationData,
        *,
        clip_id: int,
        env_index: int,
        output: str | PathLike[str],
        fps: int = 25,
        width: int = 1280,
        height: int = 720,
    ) -> None:
        self.output = Path(output).expanduser()
        if self.output.suffix.lower() != ".mp4":
            raise ValueError("visual evaluation video output must end in .mp4")
        if fps <= 0 or width <= 0 or height <= 0:
            raise ValueError("video fps, width, and height must be positive")
        if not 0 <= clip_id < len(data.names):
            raise IndexError(f"clip_id must be in [0, {len(data.names) - 1}]")
        if not 0 <= env_index < int(env.num_envs):
            raise IndexError(f"env_index must be in [0, {int(env.num_envs) - 1}]")

        self._data = data
        self._fps = fps
        self._width = width
        self._height = height
        self._layout = env.get_physics_state_layout()
        self._num_joints = int(self._layout.nq) - 7
        if self._num_joints < 0 or int(self._layout.nv) != self._num_joints + 6:
            raise ValueError("visual parkour video requires a floating-base G1 state layout")

        states = np.asarray(env.get_physics_state_snapshot(), dtype=np.float32)
        if states.ndim != 2 or states.shape[0] != int(env.num_envs):
            raise ValueError("physics-state snapshot does not match the environment batch")
        if states.shape[1] != int(self._layout.state_width):
            raise ValueError("physics-state snapshot does not match its declared layout")
        self._initial = states[env_index].copy()
        self._snapshots = [self._initial[None, :]]
        self._camera_images: list[np.ndarray | None] = [None]
        self._step_count = 0
        self._model = env.get_playback_model(env_index)
        self._boxes = data.terrain_boxes[clip_id, OFFICIAL_VARIANT].detach().to("cpu").numpy()

    def append_transition(self, state: Any) -> None:
        """Append a pre-autoreset flattened state as one physics snapshot."""
        if hasattr(state, "detach"):
            flattened = state.detach().to(device="cpu").numpy()
        else:
            flattened = np.asarray(state)
        flattened = np.asarray(flattened, dtype=np.float32).reshape(-1)
        expected = 13 + 2 * self._num_joints
        if flattened.shape != (expected,):
            raise ValueError(
                f"visual state must have width {expected}, got shape {flattened.shape}"
            )

        qpos = np.concatenate((flattened[:7], flattened[13 : 13 + self._num_joints]))
        qvel = np.concatenate((flattened[7:13], flattened[13 + self._num_joints :]))
        snapshot = self._initial.copy()
        self._step_count += 1
        snapshot[0] += self._step_count * float(self._data.control_dt)
        qpos_start = 1
        qvel_start = qpos_start + int(self._layout.nq)
        snapshot[qpos_start:qvel_start] = qpos
        snapshot[qvel_start : qvel_start + int(self._layout.nv)] = qvel
        self._snapshots.append(snapshot[None, :])
        self._camera_images.append(None)

    def set_current_camera_image(self, image: np.ndarray) -> None:
        """Attach a policy depth image to the currently selected physics frame."""
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError("camera image must be an RGB uint8 array")
        self._camera_images[-1] = image.copy()

    def render(self) -> Path:
        """Render the collected trajectory against its variant-8 box scene."""
        import mujoco
        from unisim.backend.playback import write_playback_video
        from unisim.visualization import render_many

        stride = max(1, round(1.0 / (self._fps * float(self._data.control_dt))))
        snapshots = self._snapshots[::stride]
        camera_images = self._camera_images[::stride]
        if snapshots[-1] is not self._snapshots[-1]:
            snapshots = [*snapshots, self._snapshots[-1]]
            camera_images = [*camera_images, self._camera_images[-1]]

        self.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="unisupermimic-parkour-video-") as temp_dir:
            model = self._load_model(mujoco, Path(temp_dir) / "source.mjb")
            if (
                int(model.nq) != int(self._layout.nq)
                or int(model.nv) != int(self._layout.nv)
                or int(model.nmocap) != int(self._layout.nmocap)
            ):
                raise ValueError("visual playback model does not match the rollout physics layout")

            for slot, box in enumerate(self._boxes):
                name = f"parkour_box_{slot:02d}"
                geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                if geom_id < 0:
                    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{name}/box")
                if geom_id < 0:
                    raise ValueError(f"visual playback model has no geom for {name}")
                model.geom_size[geom_id, :3] = 0.5 * box[7:10]

            playback_model = Path(temp_dir) / "parkour_clip.mjb"
            mujoco.mj_saveModel(model, str(playback_model))
            frames = render_many.render_states_get_frames_tracking(
                snapshots,
                str(playback_model),
                width=self._width,
                height=self._height,
                tracking_env_idx=0,
                max_extra_envs=0,
                cam_distance=3.0,
                cam_elevation=-15.0,
                cam_azimuth=135.0,
                render_mode="record",
            )
        if not frames:
            raise RuntimeError("visual parkour video rendering produced no frames")
        camera_images = self._fill_missing_camera_images(camera_images)
        frames = [
            self._overlay_camera_image(frame, image)
            for frame, image in zip(frames, camera_images, strict=True)
        ]
        write_playback_video(str(self.output), frames, fps=self._fps)
        return self.output

    @staticmethod
    def _fill_missing_camera_images(
        images: list[np.ndarray | None],
    ) -> list[np.ndarray | None]:
        last_image = next((image for image in images if image is not None), None)
        if last_image is None:
            return images
        filled: list[np.ndarray | None] = []
        for image in images:
            if image is not None:
                last_image = image
            filled.append(last_image)
        return filled

    @staticmethod
    def _overlay_camera_image(frame: np.ndarray, image: np.ndarray | None) -> np.ndarray:
        """Place the RayCamera depth image over the upper-right corner of a frame."""
        frame = np.asarray(frame).copy()
        if image is None:
            return frame
        height, width = frame.shape[:2]
        margin = 16
        border = 4
        target_width = min(260, width - 2 * (margin + border))
        target_height = max(1, round(target_width * image.shape[0] / image.shape[1]))
        if target_width <= 0 or target_height + 2 * (margin + border) > height:
            return frame

        y_indices = np.minimum(
            (np.arange(target_height) * image.shape[0] / target_height).astype(np.int64),
            image.shape[0] - 1,
        )
        x_indices = np.minimum(
            (np.arange(target_width) * image.shape[1] / target_width).astype(np.int64),
            image.shape[1] - 1,
        )
        resized = image[y_indices[:, None], x_indices[None, :]]
        x0 = width - margin - target_width - 2 * border
        y0 = margin
        frame[y0 : y0 + target_height + 2 * border, x0 : x0 + target_width + 2 * border] = (
            20,
            20,
            20,
        )
        frame[
            y0 + border : y0 + border + target_height,
            x0 + border : x0 + border + target_width,
        ] = resized
        return frame

    def _load_model(self, mujoco: Any, copy_path: Path) -> Any:
        source = self._model
        if isinstance(source, (str, PathLike)):
            path = Path(source)
            if path.suffix.lower() == ".mjb":
                return mujoco.MjModel.from_binary_path(str(path))
            return mujoco.MjModel.from_xml_path(str(path))
        mujoco.mj_saveModel(source, str(copy_path))
        return mujoco.MjModel.from_binary_path(str(copy_path))


__all__ = ["ParkourClipVideoRecorder"]
