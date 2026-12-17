"""Compact Parkour/PHP motions with commands, box terrain, and SVM goals."""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch

from unisupermimic.contracts.geometry import matmul, matvec, quat_to_mat

from ..kinematics import G1Kinematics
from ..motion import MotionLib

COMMAND_DIM = 15
NUM_JOINTS = 29
GOAL_FRAMES = 10
GOAL_STRIDE = 5
GOAL_DIM = GOAL_FRAMES * (2 * NUM_JOINTS + 3 + 6)


class VisualMotionLib(MotionLib):
    """Extend the repository's compact ``MotionLib`` with visual-task data.

    The pack retains the base class's ``ref``, ``names``, ``starts``, and
    ``lengths`` representation and its on-demand FK path. ``command`` is indexed
    by concatenated frame, while ``terrain_table`` is indexed by
    ``clip * num_variants + variant_slot``.
    """

    bin_frames = 10

    def __init__(
        self,
        files: str | os.PathLike[str] | Sequence[str],
        kin: G1Kinematics,
        device: str | torch.device,
        src_fps: float = 50.0,
    ):
        if isinstance(files, (str, os.PathLike)):
            files = (os.fspath(files),)
        if len(files) != 1 or not files[0].endswith(".pt"):
            raise ValueError("VisualMotionLib requires one compact .pt pack")
        super().__init__(files, kin, device, src_fps=src_fps)
        pack = _load_visual_payload(files[0])
        command = pack["command"]
        terrain = pack["terrain"]
        variants = pack["variants"]
        if (
            not isinstance(command, torch.Tensor)
            or command.ndim != 2
            or command.shape != (self.num_frames, COMMAND_DIM)
            or not command.dtype.is_floating_point
        ):
            raise ValueError(f"{files[0]}: command must be a floating (N, 15) tensor")
        if (
            not isinstance(terrain, torch.Tensor)
            or terrain.ndim != 4
            or terrain.shape[0] != len(self.names)
            or terrain.shape[-1] != 10
            or not terrain.dtype.is_floating_point
        ):
            raise ValueError(
                f"{files[0]}: terrain must be a floating (clips, variants, pool, 10) tensor"
            )
        if (
            not isinstance(variants, list)
            or not variants
            or any(
                isinstance(variant, bool) or not isinstance(variant, int) for variant in variants
            )
            or tuple(sorted(set(variants))) != tuple(variants)
            or any(variant < 0 or variant >= 10 for variant in variants)
            or terrain.shape[1] != len(variants)
        ):
            raise ValueError(f"{files[0]}: invalid terrain variant metadata")
        self._command = command.to(self.device, dtype=torch.float32)
        self._terrain = terrain.to(self.device, dtype=torch.float32)
        self.variants = torch.tensor(variants, dtype=torch.long, device=self.device)
        self.num_variants = len(variants)
        self.terrain_table = self._terrain.flatten(0, 1)
        self._body_cache = self._precompute_body_state()

    @torch.no_grad()
    def _precompute_body_state(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        chunks = []
        for start in range(0, self.num_frames, 4096):
            frames = torch.arange(start, min(start + 4096, self.num_frames), device=self.device)
            chunks.append(self.kin.forward(*self.ref_state(frames)))
        body_pos, body_quat, body_lin_vel, body_ang_vel = (
            torch.cat(parts, dim=0) for parts in zip(*chunks, strict=True)
        )
        return body_pos, body_quat, body_lin_vel, body_ang_vel

    def body_state(
        self, frames: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather the reference tracked-body state cached during initialization."""
        body_pos, body_quat, body_lin_vel, body_ang_vel = self._body_cache
        return body_pos[frames], body_quat[frames], body_lin_vel[frames], body_ang_vel[frames]

    def _build_indices(self) -> None:
        super()._build_indices()
        self.num_bins = self.num_frames // self.bin_frames + 1
        frames = torch.arange(self.num_frames, device=self.device)
        self.frame_bin = frames * self.num_bins // self.num_frames
        bins = torch.arange(self.num_bins, device=self.device)
        self.bin_start = ((bins * (self.num_frames - 2)) // self.num_bins).clamp(
            max=self.num_frames - 2
        )
        self.bin_clip = self.clip_id[self.bin_start]
        self.clip_bin_offset = torch.zeros(len(self.names), dtype=torch.long, device=self.device)

    def sample_frames(self, bins: torch.Tensor, random: torch.Tensor) -> torch.Tensor:
        """Map global return-sampler bins to frames with the reference integer layout."""
        total = self.num_frames - 2
        bins = bins.clamp(max=self.num_bins - 1)
        start = (bins * total) // self.num_bins
        span = ((bins + 1) * total // self.num_bins - start).clamp(min=1)
        return (start + (random * span).long()).clamp(max=total)

    @property
    def command(self) -> torch.Tensor:
        """Per-frame PHP direction commands, ``(N, 15)``."""
        return self._command

    @property
    def direction(self) -> torch.Tensor:
        """Alias matching SuperVisualMimic's direction-command terminology."""
        return self._command

    def terrain_ids(self, clips: torch.Tensor, variants: torch.Tensor) -> torch.Tensor:
        """Return flattened terrain-table rows for clip IDs and absolute variant IDs."""
        slots = torch.searchsorted(self.variants, variants)
        valid = (slots < self.num_variants) & (clips >= 0) & (clips < len(self.names))
        valid &= self.variants[slots.clamp(max=self.num_variants - 1)] == variants
        if not bool(valid.all()):
            raise ValueError("clip or terrain variant is outside this pack")
        return clips * self.num_variants + slots

    def terrain_for(self, clips: torch.Tensor, variants: torch.Tensor) -> torch.Tensor:
        """Gather ``(batch, pool, 10)`` boxes in each clip's world frame."""
        return self.terrain_table[self.terrain_ids(clips, variants)]

    def goal_window_indices(self, frames: torch.Tensor) -> torch.Tensor:
        """Indices ``t, t+5, ..., t+45``, clamped within each reference clip."""
        end = self.clip_end[self.clip_id[frames]]
        offsets = torch.arange(GOAL_FRAMES, device=frames.device) * GOAL_STRIDE
        return torch.minimum(frames[:, None] + offsets, end[:, None])

    def motion_goal(
        self,
        frames: torch.Tensor,
        root_pos: torch.Tensor | None = None,
        root_quat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build SVM's 670D goal relative to the current robot root.

        ``root_pos`` and ``root_quat`` (wxyz) describe the robot, not the
        reference. Omitting both uses the reference root at ``frames``. The
        layout is ``[q/dq for 10 frames, relative positions, relative rot6d]``;
        rot6d contains the first two rotation-matrix rows, matching SVM.
        """
        if (root_pos is None) != (root_quat is None):
            raise ValueError("root_pos and root_quat must be supplied together")
        future = self.goal_window_indices(frames)
        reference = self._ref[future].float()
        target_p = reference[..., :3]
        target_R = quat_to_mat(reference[..., 3:7])
        if root_pos is None:
            current = self._ref[frames].float()
            root_pos = current[:, :3]
            current_R = quat_to_mat(current[:, 3:7])
        else:
            assert root_quat is not None
            current_R = quat_to_mat(root_quat)
        current_R_t = current_R.transpose(-1, -2).unsqueeze(1)
        relative_p = matvec(current_R_t, target_p - root_pos[:, None])
        relative_R = matmul(current_R_t, target_R)
        content = torch.cat((reference[..., 7:36], reference[..., 42:71]), dim=-1)
        return torch.cat(
            (
                content.flatten(1),
                relative_p.flatten(1),
                relative_R[..., :2, :].flatten(1),
            ),
            dim=-1,
        )

    def svm_goal(
        self,
        frames: torch.Tensor,
        root_pos: torch.Tensor | None = None,
        root_quat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Alias for :meth:`motion_goal`."""
        return self.motion_goal(frames, root_pos, root_quat)


def _load_visual_payload(path: str) -> dict:
    try:
        pack = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Invalid compact visual motion library: {path}") from exc
    if not isinstance(pack, dict) or not {"command", "terrain", "variants"} <= pack.keys():
        raise ValueError(f"{path}: visual pack must contain command, terrain, and variants")
    return pack


__all__ = [
    "COMMAND_DIM",
    "GOAL_DIM",
    "GOAL_FRAMES",
    "GOAL_STRIDE",
    "VisualMotionLib",
]
