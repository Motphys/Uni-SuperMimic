"""Fixed-size device-resident replay laid out as ``(time, environment)``."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from unisupermimic.contracts import TRANSITION_ONLY_FIELDS, TensorSpec

WINDOW_FIELDS = ("s", "s1", "a", "done")
"""Transition fields every task has; ``sample_windows`` adds ``xi`` when the task has a context."""

REQUIRED_FIELDS = ("s", "s1", "a", "r", "ep_step", "done")
"""Fields the replay buffer refuses a schema without."""


class ReplayBuffer:
    """A ring of per-step transition fields with static shapes and dtypes.

    ``schema`` comes from :func:`unisupermimic.contracts.replay_schema`: the
    fields ``s``, ``s1``, ``a``, ``r``, ``done`` and ``ep_step``, the context
    ``xi`` when the task has one, and the task's per-frame tensors (``a_prev``
    and the auxiliary tensors), each with its per-environment shape and dtype.
    """

    def __init__(
        self,
        steps: int,
        num_envs: int,
        device: str | torch.device,
        schema: Mapping[str, TensorSpec],
    ):
        """Allocate one zero tensor per schema field, laid out as ``(steps, num_envs, ...)``."""
        if steps <= 0:
            raise ValueError(f"ReplayBuffer steps must be positive, got {steps}")
        if num_envs <= 0:
            raise ValueError(f"ReplayBuffer num_envs must be positive, got {num_envs}")
        self.steps = steps
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.fields = dict(schema)
        missing = [name for name in REQUIRED_FIELDS if name not in self.fields]
        if missing:
            raise ValueError(f"ReplayBuffer schema is missing the fields {missing}")
        self.frame_fields = tuple(
            name for name in self.fields if name not in TRANSITION_ONLY_FIELDS
        )
        aux_fields = tuple(name for name in self.frame_fields if name not in ("s", "xi", "a_prev"))
        self.window_fields = (
            ("s", "s1", "a") + (("xi",) if "xi" in self.fields else ()) + aux_fields + ("done",)
        )
        self.data = {}
        for key, spec in self.fields.items():
            self.data[key] = torch.zeros(
                (steps, num_envs) + spec.shape, dtype=spec.dtype, device=self.device
            )
        self.ptr = 0
        self.size = 0

    def add(self, transition: Mapping[str, torch.Tensor]) -> None:
        """Write one step's transition into the next ring slot."""
        for key in self.fields:
            self.data[key][self.ptr] = transition[key]
        self.ptr = (self.ptr + 1) % self.steps
        self.size = min(self.size + 1, self.steps)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        """Map age-ordered time indices (zero is oldest) to storage rows."""
        return (self.ptr - self.size + age) % self.steps

    def gather_windows(
        self, start: torch.Tensor, env: torch.Tensor, window: int
    ) -> dict[str, torch.Tensor]:
        """Gather windows at age-ordered starts and environment rows.

        Ages run from zero (oldest) to ``size - window``; out-of-range starts
        wrap around the ring without an error. Returned fields include rewards
        for task-owned fits in addition to the world-model window fields.
        """
        if not 1 <= window <= self.size:
            raise ValueError(f"window length must be in [1, {self.size}], got {window}")
        if start.ndim != 1 or env.shape != start.shape:
            raise ValueError("start and env must be one-dimensional tensors of the same length")
        ages = start.unsqueeze(-1) + torch.arange(window, device=self.device)
        rows = self._row(ages)
        envs = env.unsqueeze(-1).expand_as(rows)
        out = {key: self.data[key][rows, envs] for key in (*self.window_fields, "r")}
        done = out["done"].float()
        mask = torch.cumprod(
            torch.cat((torch.ones(start.shape[0], 1, device=self.device), 1 - done[:, :-1]), -1),
            -1,
        )
        out["mask"] = mask
        return out

    def sample_windows(self, batch: int, window: int) -> dict[str, torch.Tensor]:
        """Sample ``window``-step windows and mask transitions after episode ends."""
        if not 1 <= window <= self.size:
            raise ValueError(f"window length must be in [1, {self.size}], got {window}")
        start = torch.randint(0, self.size - window + 1, (batch,), device=self.device)
        env = torch.randint(0, self.num_envs, (batch,), device=self.device)
        gathered = self.gather_windows(start, env, window)
        return {key: gathered[key] for key in (*self.window_fields, "mask")}

    def sample_starts(
        self,
        batch: int,
        history: int,
        exam_rows: int = 0,
        exam_prob: float = 0.0,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Sample imagination starts and oldest-first, boundary-padded histories.

        With ``exam_rows`` > 0 and ``exam_prob`` > 0, each start is drawn from
        the last ``exam_rows`` environment rows (the exam worlds) with
        probability ``exam_prob`` and uniformly from the remaining practice
        rows otherwise — BlinkMimic2's ``--start_prac_frac`` split, so policy
        imagination concentrates on full-clip exam transitions.
        """
        if self.size == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        if history < 1:
            raise ValueError(f"history length must be positive, got {history}")
        if exam_rows < 0 or exam_rows > self.num_envs:
            raise ValueError(f"exam_rows must be in [0, {self.num_envs}], got {exam_rows}")
        if not 0.0 <= exam_prob <= 1.0:
            raise ValueError(f"exam_prob must be in [0, 1], got {exam_prob}")
        age = torch.randint(0, self.size, (batch,), device=self.device)
        if 0 < exam_rows < self.num_envs and exam_prob > 0.0:
            practice = torch.randint(0, self.num_envs - exam_rows, (batch,), device=self.device)
            exam = torch.randint(0, exam_rows, (batch,), device=self.device) + (
                self.num_envs - exam_rows
            )
            pick_exam = torch.rand(batch, device=self.device) < exam_prob
            env = torch.where(pick_exam, exam, practice)
        else:
            env = torch.randint(0, self.num_envs, (batch,), device=self.device)
        row = self._row(age)
        ep_step = self.data["ep_step"][row, env].long()
        back = torch.arange(history - 1, -1, -1, device=self.device)
        back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))
        back = torch.minimum(back, age.unsqueeze(-1))
        history_rows = self._row(age.unsqueeze(-1) - back)
        history_envs = env.unsqueeze(-1).expand_as(history_rows)
        start = {key: self.data[key][row, env] for key in self.frame_fields}
        frames = {key: self.data[key][history_rows, history_envs] for key in self.frame_fields}
        return start, frames


__all__ = ["REQUIRED_FIELDS", "ReplayBuffer", "WINDOW_FIELDS"]
