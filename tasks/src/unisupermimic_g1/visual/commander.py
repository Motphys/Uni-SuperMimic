"""Give vision policies direction commands from progress along a reference route.

The recorded 15-way direction is selected at the route frame the robot has
reached, rather than at the frame dictated by the clock. Straight segments also
correct lateral and heading errors, while turns wait for the robot's heading and
obstacle neighbourhoods keep the recorded command unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .crossing import Obstacles
from .motion import COMMAND_DIM

DIRECTION_DIM = COMMAND_DIM
DIRECTION_TURN_RATE = (0, 0, 45, 90, -45, -90, 0, 45, 90, -45, -90, 0, 0, 0, 0)
DIRECTION_LEFT_OF = (0, 2, 3, 3, 1, 4, 7, 8, 8, 6, 9, 11, 12, 13, 14)
DIRECTION_RIGHT_OF = (0, 4, 1, 2, 5, 5, 9, 6, 7, 10, 10, 11, 12, 13, 14)

_STAND, _WALK, _RUN = 0, 1, 6


@dataclass(frozen=True)
class CommanderCfg:
    """Progress, steering, and rollout limits for evaluation-time commanding."""

    enabled: bool = False
    window: float = 0.5
    reach: int = 2
    slow: float = 0.25
    moving: float = 0.5
    stride: float = 0.2
    turned: float = math.radians(10.0)
    gain: float = 1.0
    approach: float = math.radians(30.0)
    engage: float = math.radians(15.0)
    release: float = math.radians(5.0)
    smooth: float = 0.2
    lead: float = 0.75
    trail: float = 0.75
    time_limit: float = 1.5


def _settles(low: torch.Tensor, below: torch.Tensor) -> torch.Tensor:
    """Extend low-speed stretches through hysteresis in both time directions."""

    def after(low: torch.Tensor, below: torch.Tensor) -> torch.Tensor:
        frames = torch.arange(low.shape[1], device=low.device).expand_as(low)
        never = torch.full_like(frames, -1)
        last_low = torch.where(low, frames, never).cummax(dim=1).values
        last_break = torch.where(below, never, frames).cummax(dim=1).values
        return below & (last_low > last_break)

    return after(low, below) | after(low.flip(1), below.flip(1)).flip(1)


class Commander:
    """Select a reference frame and direction index for each robot."""

    def __init__(
        self,
        cfg: CommanderCfg,
        step_dt: float,
        device: str | torch.device,
    ) -> None:
        if step_dt <= 0.0:
            raise ValueError("step_dt must be positive")
        self.cfg = cfg
        self._step_dt = step_dt
        self._turn_sign = torch.tensor(DIRECTION_TURN_RATE, device=device).sign()
        self._left_of = torch.tensor(DIRECTION_LEFT_OF, device=device)
        self._right_of = torch.tensor(DIRECTION_RIGHT_OF, device=device)
        self._window = torch.arange(round(cfg.window / step_dt) + 1, device=device)

    def reset(
        self,
        path: torch.Tensor,
        heading: torch.Tensor,
        commands: torch.Tensor,
        lengths: torch.Tensor,
        obstacles: Obstacles,
    ) -> None:
        """Start every robot at frame zero of its padded reference route."""
        cfg = self.cfg
        num_routes, num_frames = commands.shape
        frames = torch.arange(num_frames, device=path.device).expand(num_routes, -1)
        self.last = lengths - 1
        self._path = path
        self._heading = heading
        self._commands = commands
        self._rows = torch.arange(num_routes, device=path.device)

        stride = max(round(cfg.stride / self._step_dt), 1)
        ahead = torch.minimum(frames + stride, self.last[:, None])
        behind = (frames - stride).clamp(min=0)
        travel = self._at(path, ahead) - self._at(path, behind)
        seconds = (ahead - behind).clamp(min=1) * self._step_dt
        self._speed = travel.norm(dim=-1) / seconds
        self._tangent = torch.atan2(travel[..., 1], travel[..., 0])
        self._timed = _settles(self._speed < cfg.slow, self._speed < cfg.moving)
        self._timed |= commands == _STAND
        self._turn = self._turn_sign[commands] * ~self._timed

        step = (path[:, 1:] - path[:, :-1]).norm(dim=-1)
        travelled = torch.cat([torch.zeros_like(step[:, :1]), step.cumsum(dim=1)], dim=1)
        near = torch.zeros_like(self._timed)
        for slot in range(obstacles.exists.shape[1]):
            first = travelled.gather(1, obstacles.first[:, slot : slot + 1])
            last = travelled.gather(1, obstacles.last[:, slot : slot + 1])
            within = (travelled >= first - cfg.lead) & (travelled <= last + cfg.trail)
            near |= obstacles.exists[:, slot : slot + 1] & within
        straight = (commands == _WALK) | (commands == _RUN)
        self._steers = straight & ~self._timed & ~near

        self.frame = torch.zeros_like(lengths)
        self._error = torch.zeros(num_routes, device=path.device)
        self._swap = torch.zeros_like(lengths)

    @staticmethod
    def _at(table: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        rows = torch.arange(table.shape[0], device=table.device)[:, None]
        return table[rows, frames]

    def __call__(
        self,
        robot_xy: torch.Tensor,
        yaw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the reached route frame and 15-way direction index per robot."""
        cfg, rows = self.cfg, self._rows

        here = self.frame
        ahead = torch.minimum(here[:, None] + self._window, self.last[:, None])
        offset = self._at(self._path, ahead) - robot_xy[:, None]
        nearest = ahead[rows, offset.norm(dim=-1).argmin(dim=-1)]
        nearest = torch.minimum(nearest, here + cfg.reach)
        onward = torch.maximum(nearest, here + self._timed[rows, here])

        turn = self._turn[rows, here]
        short = self._heading[rows, here] - yaw
        short = turn * torch.atan2(short.sin(), short.cos())
        through = torch.where(short > cfg.turned, here, torch.maximum(nearest, here + 1))
        frame = torch.where(turn != 0, through, onward).clamp(max=self.last)
        self.frame = frame

        tangent = self._tangent[rows, frame]
        offset = robot_xy - self._path[rows, frame]
        left = tangent.cos() * offset[:, 1] - tangent.sin() * offset[:, 0]
        speed = self._speed[rows, frame].clamp(min=cfg.slow)
        back = torch.atan(cfg.gain * left / speed).clamp(-cfg.approach, cfg.approach)
        error = self._heading[rows, frame] - back - yaw
        error = torch.atan2(error.sin(), error.cos())
        steers = self._steers[rows, frame]
        blend = 1.0 if cfg.smooth <= 0.0 else min(self._step_dt / cfg.smooth, 1.0)
        error = self._error + blend * (error - self._error)
        self._error = error = torch.where(steers, error, torch.zeros_like(error))

        swap = self._swap
        swap = torch.where(error > cfg.engage, torch.ones_like(swap), swap)
        swap = torch.where(error < -cfg.engage, -torch.ones_like(swap), swap)
        swap = torch.where(swap * error < cfg.release, torch.zeros_like(swap), swap)
        self._swap = swap = torch.where(steers, swap, torch.zeros_like(swap))

        command = self._commands[rows, frame]
        held = torch.where(swap > 0, self._left_of[command], command)
        held = torch.where(swap < 0, self._right_of[command], held)
        return frame, held


__all__ = [
    "DIRECTION_DIM",
    "DIRECTION_LEFT_OF",
    "DIRECTION_RIGHT_OF",
    "DIRECTION_TURN_RATE",
    "Commander",
    "CommanderCfg",
]
