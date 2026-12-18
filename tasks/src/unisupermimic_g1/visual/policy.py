"""SuperVisualMimic's motion/vision encoders and shared G1 action decoder.

The goal packs the 670-wide motion goal and the 5061-wide vision goal. After
every forward, ``auxiliary_loss()`` returns one alignment loss per batch row for
the learner's actor-loss hook.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from unisupermimic import RunningNorm, run_mlp

OBS_DIM = 93
MOTION_GOAL_DIM = 670
VISION_IMAGE_SHAPE = (58, 87)
VISION_COMMAND_DIM = 15
VISION_GOAL_DIM = VISION_IMAGE_SHAPE[0] * VISION_IMAGE_SHAPE[1] + VISION_COMMAND_DIM
ACTION_DIM = 29
HISTORY_LENGTH = 10
LATENT_DIM = 32
HIDDEN_DIMS = (2048, 1024, 512, 256)
LATENT_BC_WEIGHT = 0.1
VISION_AUX_KEY = "vision"


def _build_mlp(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    current_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.extend((nn.Linear(current_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()))
        current_dim = hidden_dim
    layers.append(nn.Linear(current_dim, output_dim))
    return nn.Sequential(*layers)


class DepthEncoder(nn.Module):
    """Encode a 58x87 depth image, a 15-wide command and normalized proprio history."""

    def __init__(
        self,
        image_shape: tuple[int, int] = VISION_IMAGE_SHAPE,
        command_dim: int = VISION_COMMAND_DIM,
        obs_dim: int = OBS_DIM,
        history_length: int = HISTORY_LENGTH,
        hidden_dims: Sequence[int] = HIDDEN_DIMS,
        latent_dim: int = LATENT_DIM,
        feature_dim: int = 128,
        *,
        amp_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.image_shape = image_shape
        self.num_pixels = image_shape[0] * image_shape[1]
        self.command_dim = command_dim
        self.amp_dtype = amp_dtype
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.ELU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ELU(inplace=True),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat_dim = self.cnn(torch.zeros(1, 1, *image_shape)).shape[1]
        self.project = nn.Linear(flat_dim, feature_dim)
        self.mlp = _build_mlp(
            feature_dim + command_dim + history_length * obs_dim,
            hidden_dims,
            latent_dim,
        )

    def embed(self, goal: torch.Tensor) -> torch.Tensor:
        """Return the CNN features followed by the unnormalized command."""
        image = goal[:, : self.num_pixels].reshape(-1, 1, *self.image_shape)
        feature = F.elu(self.project(self.cnn(image)))
        return torch.cat((feature, goal[:, self.num_pixels :]), dim=-1)

    def head(self, embedding: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        """Encode the goal embedding together with the flattened proprio history."""
        return run_mlp(
            self.mlp,
            torch.cat((embedding, history.flatten(start_dim=1)), dim=-1),
            self.amp_dtype,
        )

    def forward(self, goal: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        """Encode a depth/command goal and its corresponding history."""
        return self.head(self.embed(goal), history)


class VisualPolicy(nn.Module):
    """Route contiguous motion/vision slots through separate encoders and one decoder."""

    uses_aux = True

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        goal_dim: int = MOTION_GOAL_DIM + VISION_GOAL_DIM,
        action_dim: int = ACTION_DIM,
        hist: int = HISTORY_LENGTH,
        z_dim: int = LATENT_DIM,
        hidden: Sequence[int] = HIDDEN_DIMS,
        *,
        image_shape: tuple[int, int] = VISION_IMAGE_SHAPE,
        command_dim: int = VISION_COMMAND_DIM,
        latent_bc_weight: float = LATENT_BC_WEIGHT,
        slot_mix: Mapping[str, float] | None = None,
        amp_dtype: torch.dtype | None = None,
        no_sync: bool = False,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.goal_dim = goal_dim
        self.action_dim = action_dim
        self.hist = hist
        self.z_dim = z_dim
        self.latent_bc_weight = latent_bc_weight
        self.amp_dtype = amp_dtype
        self._task_names = ("motion", "vision")
        self._aux_loss = torch.zeros(0)

        self.obs_normalizer = RunningNorm(obs_dim, no_sync=no_sync)
        self.goal_normalizers = nn.ModuleDict(
            {"motion": RunningNorm(MOTION_GOAL_DIM, no_sync=no_sync)}
        )
        self.encoders = nn.ModuleDict(
            {
                "motion": _build_mlp(MOTION_GOAL_DIM, hidden, z_dim),
                "vision": DepthEncoder(
                    image_shape=image_shape,
                    command_dim=command_dim,
                    obs_dim=obs_dim,
                    history_length=hist,
                    hidden_dims=hidden,
                    latent_dim=z_dim,
                    amp_dtype=amp_dtype,
                ),
            }
        )
        self.decoder = _build_mlp(z_dim + hist * obs_dim, hidden, action_dim)
        self.set_slot_mix({"motion": 0.5, "vision": 0.5} if slot_mix is None else slot_mix)

    @property
    def muon_modules(self) -> tuple[nn.Module, ...]:
        """Expose only MLPs so Muon still selects their interior Linear weights."""
        vision = cast(DepthEncoder, self.encoders["vision"])
        return (self.encoders["motion"], vision.mlp, self.decoder)

    def set_slot_mix(self, slot_mix: Mapping[str, float]) -> None:
        """Set contiguous motion/vision fractions; omitted task fractions are zero."""
        unknown = set(slot_mix) - set(self._task_names)
        if unknown:
            raise ValueError(f"slot_mix has unknown tasks {sorted(unknown)}")
        fractions = [float(slot_mix.get(name, 0.0)) for name in self._task_names]
        if any(fraction < 0.0 for fraction in fractions):
            raise ValueError(f"slot_mix fractions must be non-negative; got {slot_mix}")
        total = sum(fractions)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"slot_mix must sum to 1.0; got {total}")
        self._slot_fractions = fractions

    def slot_ranges(self, batch_size: int) -> list[tuple[int, int]]:
        """Return motion then vision ``[lo, hi)`` ranges, with vision taking the remainder."""
        ranges: list[tuple[int, int]] = []
        offset = 0
        last = len(self._slot_fractions) - 1
        for index, fraction in enumerate(self._slot_fractions):
            high = batch_size if index == last else offset + int(round(batch_size * fraction))
            ranges.append((offset, high))
            offset = high
        return ranges

    def _motion_goal(
        self,
        goal: torch.Tensor | None,
        lo: int,
        hi: int,
    ) -> torch.Tensor:
        if goal is None:
            raise ValueError("VisualPolicy needs a motion goal while the motion slot is non-empty")
        return self.goal_normalizers["motion"](goal[lo:hi, :MOTION_GOAL_DIM])

    def forward(
        self,
        obs_hist: torch.Tensor,
        goal: torch.Tensor | None,
        aux: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Decode actions for ``(batch, 10, 93)`` proprio and per-slot goals."""
        batch_size = obs_hist.shape[0]
        (motion_lo, motion_hi), (vision_lo, vision_hi) = self.slot_ranges(batch_size)
        history = self.obs_normalizer(obs_hist)
        encoded: list[torch.Tensor] = []
        vision_embedding: torch.Tensor | None = None

        if motion_lo < motion_hi:
            motion = run_mlp(
                self.encoders["motion"],
                self._motion_goal(goal, motion_lo, motion_hi),
                self.amp_dtype,
            )
            encoded.append(motion)
        if vision_lo < vision_hi:
            if goal is None:
                raise ValueError(
                    "VisualPolicy needs a packed goal while the vision slot is non-empty"
                )
            vision = cast(DepthEncoder, self.encoders["vision"])
            vision_embedding = vision.embed(goal[vision_lo:vision_hi, MOTION_GOAL_DIM:])
            encoded.append(vision.head(vision_embedding, history[vision_lo:vision_hi]))

        self._aux_loss = self._compute_auxiliary_loss(
            goal,
            history,
            vision_embedding,
            (motion_lo, motion_hi),
            (vision_lo, vision_hi),
        )
        latent = torch.cat([torch.tanh(output) for output in encoded], dim=0)
        return run_mlp(
            self.decoder,
            torch.cat((latent, history.flatten(start_dim=1)), dim=-1),
            self.amp_dtype,
        )

    def _compute_auxiliary_loss(
        self,
        goal: torch.Tensor | None,
        history: torch.Tensor,
        vision_embedding: torch.Tensor | None,
        motion_slot: tuple[int, int],
        vision_slot: tuple[int, int],
    ) -> torch.Tensor:
        batch_size = history.shape[0]
        output = torch.zeros(batch_size, device=history.device, dtype=torch.float32)
        motion_lo, motion_hi = motion_slot
        vision_lo, vision_hi = vision_slot
        if (
            not self.training
            or self.latent_bc_weight == 0.0
            or motion_lo == motion_hi
            or vision_lo == vision_hi
        ):
            return output

        assert vision_embedding is not None
        vision = cast(DepthEncoder, self.encoders["vision"])
        z_vision = torch.tanh(vision.head(vision_embedding, history[vision_lo:vision_hi].detach()))
        with torch.no_grad():
            motion_goal = self._motion_goal(goal, vision_lo, vision_hi).detach()
            z_motion = torch.tanh(run_mlp(self.encoders["motion"], motion_goal, self.amp_dtype))
        output[vision_lo:vision_hi] = self.latent_bc_weight * ((z_vision - z_motion) ** 2).mean(
            dim=-1
        )
        return output

    def auxiliary_loss(self) -> torch.Tensor:
        """Return the latest forward's per-row loss; only vision rows can be nonzero."""
        return self._aux_loss

    def auxiliary_stats(self) -> dict[str, torch.Tensor]:
        """Expose the detached mean alignment loss under the reference metric name."""
        if self._aux_loss.numel() == 0:
            return {}
        return {"bc_loss": self._aux_loss.mean().detach()}

    def update_normalizers(
        self,
        obs: torch.Tensor,
        goal: torch.Tensor | None,
        aux: Mapping[str, torch.Tensor],
    ) -> None:
        """Update proprio and motion statistics, never depth or command statistics."""
        del aux
        self.obs_normalizer.update(obs)
        motion_lo, motion_hi = self.slot_ranges(obs.shape[0])[0]
        if motion_lo < motion_hi:
            if goal is None:
                raise ValueError(
                    "VisualPolicy needs a motion goal while the motion slot is non-empty"
                )
            normalizer = cast(RunningNorm, self.goal_normalizers["motion"])
            normalizer.update(goal[motion_lo:motion_hi, :MOTION_GOAL_DIM])

    @torch.jit.unused
    def update_normalization(
        self,
        obs: torch.Tensor,
        goal: torch.Tensor | None,
        aux: Mapping[str, torch.Tensor],
    ) -> None:
        """Reference-compatible alias for :meth:`update_normalizers`."""
        self.update_normalizers(obs, goal, aux)


__all__ = [
    "ACTION_DIM",
    "HIDDEN_DIMS",
    "HISTORY_LENGTH",
    "LATENT_BC_WEIGHT",
    "LATENT_DIM",
    "MOTION_GOAL_DIM",
    "OBS_DIM",
    "VISION_AUX_KEY",
    "VISION_COMMAND_DIM",
    "VISION_GOAL_DIM",
    "VISION_IMAGE_SHAPE",
    "DepthEncoder",
    "VisualPolicy",
]
