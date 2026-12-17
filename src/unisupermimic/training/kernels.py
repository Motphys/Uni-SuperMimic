"""Capturable tensor operators of the reference SuperMimic algorithm.

These functions compose task heads but own no learner state. Downstream loops
can call them directly, compile them, or place them inside ``CapturedUpdate``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any, Protocol, cast

import torch
import torch.nn as nn

from unisupermimic.contracts.codec import StateCodec, state_stack_dim
from unisupermimic.contracts.mdp import SuperMimicMdp, mdp_dynamics_action
from unisupermimic.contracts.schema import Aux
from unisupermimic.training.graphs import cumprod_without_host_sync


class _Optimizer(Protocol):
    """The optimizer members the generic update kernels call."""

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear parameter gradients."""
        ...

    def step(self) -> None:
        """Apply one parameter update."""
        ...


def world_model_steps(codec: StateCodec, window: int) -> int:
    """Return how many transitions a codec scores in a window of recorded states."""
    steps = window - int(getattr(codec, "drop_last_window_action", False))
    if steps < 1:
        raise ValueError("world-model window must contain at least one scored transition")
    return steps


def world_model_rollout(
    codec: StateCodec,
    step: Callable[[Any, torch.Tensor, torch.Tensor | None, Aux], Any],
    states: torch.Tensor,
    actions: torch.Tensor,
    contexts: torch.Tensor | None,
    aux: Mapping[str, torch.Tensor],
    window: int,
    normalize_context: Callable[[torch.Tensor], torch.Tensor],
) -> Any:
    """Roll a differentiable world model over a batch of fixed-length windows."""
    state = codec.unflatten(states[:, 0])
    predictions = []
    for index in range(world_model_steps(codec, window)):
        normalized = None if contexts is None else normalize_context(contexts[:, index])
        step_aux = {name: value[:, index] for name, value in aux.items()}
        state = step(state, actions[:, index], normalized, step_aux)
        predictions.append(state)
    return state_stack_dim(predictions, 1)


def world_model_error(
    codec: StateCodec,
    predicted: Any,
    next_states: torch.Tensor,
    mask: torch.Tensor,
    std: torch.Tensor,
    error_floor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the episode-masked window loss and final-step error.

    A codec can replace the default running-standardized increment loss with
    ``window_error(predicted, target, mask)``; the default path is unchanged.
    """
    window_error = getattr(codec, "window_error", None)
    if window_error is not None:
        steps = world_model_steps(codec, next_states.shape[1])
        return cast(
            "tuple[torch.Tensor, torch.Tensor]",
            window_error(predicted, codec.unflatten(next_states[:, :steps]), mask[:, :steps]),
        )
    std = torch.maximum(std, error_floor)
    error = (codec.error(predicted, codec.unflatten(next_states)) / std) ** 2
    error = error.mean(-1)
    return (error * mask).sum() / next_states.shape[0], error[:, -1]


def imagined_step(
    state: Any,
    obs_hist: torch.Tensor,
    previous_action: torch.Tensor | None,
    context: torch.Tensor | None,
    aux: Aux,
    normalized_context: torch.Tensor | None,
    goal: torch.Tensor | None,
    *,
    actor: Callable[..., torch.Tensor],
    mdp: SuperMimicMdp,
    world_model_step: Callable[[Any, torch.Tensor, torch.Tensor | None, Aux], Any],
    actor_uses_aux: bool = False,
) -> tuple[Any, torch.Tensor, torch.Tensor, Aux, torch.Tensor | None]:
    """Act, transform the action, predict, advance aux and shift observation history."""
    actor_output = actor(obs_hist, goal, aux) if actor_uses_aux else actor(obs_hist, goal)
    action, controlled_aux = mdp_dynamics_action(mdp, state, actor_output, aux)
    next_state = world_model_step(state, action, normalized_context, controlled_aux)
    if getattr(mdp, "aux_advance_reads_step", False):
        advance = cast("Callable[..., Aux]", mdp.advance_aux)
        next_aux = advance(controlled_aux, next_state=next_state, action=action)
    else:
        next_aux = mdp.advance_aux(controlled_aux)
    previous = action if mdp.uses_previous_action else None
    obs = mdp.add_noise(mdp.observe(next_state, previous, context, next_aux))
    next_hist = torch.cat((obs_hist[:, 1:], obs.unsqueeze(1)), 1)
    next_goal = mdp.goal(next_state, next_aux)
    return next_state, action, next_hist, next_aux, next_goal


def survival_weighted_objective(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    *,
    fail_penalty: float = 0.0,
    capturable: bool = False,
    bootstrap: torch.Tensor | None = None,
    value_mean: torch.Tensor | None = None,
    value_std: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the survival/discount-weighted objective, survival and detached reward sum."""
    horizon, batch_size = rewards.shape
    alive = cumprod_without_host_sync(1 - dones) if capturable else torch.cumprod(1 - dones, 0)
    continuation = torch.cat((torch.ones(1, batch_size, device=rewards.device), alive[:-1]), 0)
    discount = gamma ** torch.arange(horizon, device=rewards.device, dtype=torch.float32).unsqueeze(
        -1
    )
    actor_rewards = rewards - fail_penalty * dones if fail_penalty else rewards
    objective = (discount * continuation * actor_rewards).sum(0)
    survival = alive[-1]
    reward_sum = (continuation * rewards).detach().sum(0)
    if bootstrap is not None:
        assert value_mean is not None and value_std is not None
        objective = objective + gamma**horizon * survival * (bootstrap * value_std + value_mean)
    return objective, survival, reward_sum


def td_lambda(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    """Compute TD(lambda) targets for time-major rewards and ``horizon + 1`` values."""
    target = values[-1]
    targets = []
    for index in range(rewards.shape[0] - 1, -1, -1):
        target = rewards[index] + gamma * (1 - dones[index]) * (
            (1 - lam) * values[index + 1] + lam * target
        )
        targets.append(target)
    return torch.stack(targets[::-1])


def clip_policy_gradients(parameters: Iterable[nn.Parameter], *, no_sync: bool) -> torch.Tensor:
    """Apply global-norm 1.0 and value 0.1 clipping; mask non-finite grads on device."""
    parameters = list(parameters)
    grad_norm = nn.utils.clip_grad_norm_(parameters, 1.0)
    nn.utils.clip_grad_value_(parameters, 0.1)
    if no_sync:
        finite = torch.isfinite(grad_norm)
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad.copy_(torch.where(finite, parameter.grad, 0.0))
    return grad_norm


def policy_gradient_step(
    actor: nn.Module,
    optimizer: _Optimizer,
    *,
    no_sync: bool,
    update_ema: Callable[[], None] | None = None,
) -> torch.Tensor:
    """Clip, apply one policy optimizer step and optionally advance the policy EMA."""
    grad_norm = clip_policy_gradients(actor.parameters(), no_sync=no_sync)
    if no_sync or torch.isfinite(grad_norm):
        optimizer.step()
    if update_ema is not None:
        update_ema()
    return grad_norm


def critic_regression(
    critic: nn.Module,
    optimizer: _Optimizer,
    flat_input: torch.Tensor,
    flat_targets: torch.Tensor,
    *,
    epochs: int,
    minibatches: int,
) -> torch.Tensor:
    """Fit a value regressor over shuffled minibatches with global-norm clipping."""
    num_samples = flat_input.shape[0]
    minibatch_size = num_samples // minibatches
    if minibatch_size == 0:
        raise ValueError("critic_minibatches exceeds the number of imagined transitions")
    value_loss = torch.zeros((), device=flat_input.device)
    for _ in range(epochs):
        permutation = torch.randperm(num_samples, device=flat_input.device)
        for index in range(minibatches):
            indices = permutation[index * minibatch_size : (index + 1) * minibatch_size]
            value_loss = ((critic(flat_input[indices]) - flat_targets[indices]) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            value_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            optimizer.step()
    return value_loss


__all__ = [
    "clip_policy_gradients",
    "critic_regression",
    "imagined_step",
    "policy_gradient_step",
    "survival_weighted_objective",
    "td_lambda",
    "world_model_error",
    "world_model_rollout",
    "world_model_steps",
]
