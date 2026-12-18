"""Observation histories and inference with a trained actor."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import torch
import torch.nn as nn

from unisupermimic.contracts import (
    STATE_KEY,
    SuperMimicActor,
    SuperMimicMdp,
    aux_specs,
    mdp_dynamics_action,
)


class ObservationHistory:
    """The actor's observation history: the last ``length`` frames per environment, oldest first.

    A new episode starts with its first observation repeated over the whole
    history. ``push_`` rewrites the buffer in place (for bodies captured in a
    CUDA graph); ``push`` returns a new tensor and keeps the buffer in sync.
    """

    def __init__(self, num_envs: int, length: int, obs_dim: int, device: str | torch.device):
        """Allocate a zero history of ``length`` frames for every environment."""
        if length < 1:
            raise ValueError(f"observation history length must be positive, got {length}")
        self.values = torch.zeros(num_envs, length, obs_dim, device=device)

    @property
    def device(self) -> torch.device:
        """The device of the history buffer."""
        return self.values.device

    def fill_(self, obs: torch.Tensor) -> torch.Tensor:
        """Restart every row with ``obs`` repeated over the history."""
        self.values.copy_(obs.unsqueeze(1).expand(-1, self.values.shape[1], -1))
        return self.values

    def set_rows_(self, env_ids: torch.Tensor, obs: torch.Tensor) -> None:
        """Overwrite the selected rows with ``obs`` (one frame per selected row) repeated."""
        self.values[env_ids] = obs.unsqueeze(1).expand(-1, self.values.shape[1], -1)

    def push_(self, obs: torch.Tensor, fresh: torch.Tensor | None = None) -> torch.Tensor:
        """Append ``obs`` in place; rows where ``fresh`` is true restart from ``obs``."""
        shifted = torch.cat((self.values[:, 1:], obs.unsqueeze(1)), 1)
        if fresh is None:
            self.values.copy_(shifted)
        else:
            self.values.copy_(
                torch.where(fresh[:, None, None], obs.unsqueeze(1).expand_as(self.values), shifted)
            )
        return self.values

    def push(self, obs: torch.Tensor) -> torch.Tensor:
        """Append ``obs`` and return the new history."""
        self.values = torch.cat((self.values[:, 1:], obs.unsqueeze(1)), dim=1)
        return self.values


class ActorRunner:
    """Run a trained actor on an environment's published records, without noise.

    This is the inference counterpart of the learner's collection step: the
    observation history, the goal and the actor forward, with no observation
    noise, no normalizer updates and no EMA bookkeeping. Inputs are computed by
    the MDP on the environment device and moved to ``device`` for the actor.
    """

    def __init__(
        self,
        actor: nn.Module,
        mdp: SuperMimicMdp,
        num_envs: int,
        *,
        device: str | torch.device | None = None,
        action_clip: float | None = None,
    ):
        """Bind the actor and the MDP, and allocate the history on the actor's device."""
        if not isinstance(actor, SuperMimicActor):
            raise TypeError(
                f"{type(actor).__name__} does not provide the SuperMimic actor contract"
            )
        self.actor = actor
        self.mdp = mdp
        self.num_envs = num_envs
        self.device = (
            next(cast(nn.Module, actor).parameters()).device
            if device is None
            else torch.device(device)
        )
        self.action_clip = action_clip
        self.obs_hist = ObservationHistory(num_envs, mdp.history_length, mdp.obs_dim, self.device)
        self._aux_names = tuple(aux_specs(mdp))
        self._real_observation = getattr(mdp, "real_observation", mdp.observe)

    def _observation(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """The current real observation of a record, computed on the MDP's device."""
        state = self.mdp.codec.unflatten(record["s"])
        aux = {name: record[name] for name in self._aux_names}
        return self._real_observation(state, record.get("a_prev"), record.get("xi"), aux).to(
            self.device
        )

    def _goal(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor | None:
        """The current goal of a record, or ``None`` for a task without one."""
        state = self.mdp.codec.unflatten(record["s"])
        aux = {name: record[name] for name in self._aux_names}
        goal = self.mdp.goal(state, aux)
        return None if goal is None else goal.to(self.device)

    def restart(self, record: Mapping[str, torch.Tensor]) -> None:
        """Start every episode from ``record`` (the first step after a full reset)."""
        self.obs_hist.fill_(self._observation(record))

    def restart_rows(self, record: Mapping[str, torch.Tensor], env_ids: torch.Tensor) -> None:
        """Restart the selected episodes from ``record`` (a partial reset).

        The selected rows are gathered first, so the MDP heads run on
        ``len(env_ids)`` rows exactly as they do for a selected-row reset.
        """
        rows = {
            name: value[env_ids]
            for name, value in record.items()
            if isinstance(value, torch.Tensor)
        }
        self.obs_hist.set_rows_(env_ids.to(self.device), self._observation(rows))

    def act(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Return the actions of the current ``state.info[STATE_KEY]`` record, on ``device``."""
        aux = {name: record[name] for name in self._aux_names}
        history = self.obs_hist.push(self._observation(record))
        goal = self._goal(record)
        if getattr(self.actor, "uses_aux", False):
            actor_with_aux = cast(
                "Callable[[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]], torch.Tensor]",
                self.actor,
            )
            actor_output = actor_with_aux(history, goal, aux)
        else:
            actor_output = self.actor(history, goal)
        action = actor_output
        if self.action_clip is not None:
            action = torch.clamp(action, -self.action_clip, self.action_clip)
        state = self.mdp.codec.unflatten(record["s"])
        action, _ = mdp_dynamics_action(self.mdp, state, action, aux)
        return action


def current_record(info: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    """Return the learner's current-state record from a state's ``info``."""
    record: Mapping[str, torch.Tensor] = info[STATE_KEY]
    return record


__all__ = ["ActorRunner", "ObservationHistory", "current_record"]
