"""Tensor operations for first-order-gradient-fidelity training."""

from __future__ import annotations

from typing import Any

import torch


class MedianActionGradientCap(torch.autograd.Function):
    """Identity forward; cap each row's backward gradient at a batch-median multiple."""

    @staticmethod
    def forward(ctx, action: torch.Tensor, cap: float) -> torch.Tensor:
        ctx.cap = cap
        return action

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, None]:
        grad = grad_outputs[0]
        norm = grad.norm(dim=-1)
        threshold = ctx.cap * norm.median()
        scale = (threshold / (norm + 1e-8)).clamp(max=1.0)
        return grad * scale.unsqueeze(-1), None


def cap_action_gradients(action: torch.Tensor, cap: float) -> torch.Tensor:
    """Apply per-trajectory median capping when ``cap`` is positive."""
    if cap <= 0.0:
        return action
    return MedianActionGradientCap.apply(action, cap)


def failure_targets(
    hard_done: torch.Tensor,
    truncated: torch.Tensor,
    bootstrap: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Discounted real failure targets and a mask excluding truncated windows."""
    done = hard_done.float()
    targets = torch.empty_like(done)
    following = bootstrap
    for index in range(done.shape[1] - 1, -1, -1):
        following = done[:, index] + (1.0 - done[:, index]) * gamma * following
        targets[:, index] = following
    return targets, ~truncated.any(dim=1)


def real_value_targets(
    rewards: torch.Tensor,
    hard_done: torch.Tensor,
    bootstrap: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Physical returns over a real window with an EMA-critic bootstrap."""
    survival = torch.cumprod(
        torch.cat((torch.ones_like(hard_done[:, :1]), 1.0 - hard_done[:, :-1].float()), dim=1),
        dim=1,
    )
    discounts = gamma ** torch.arange(rewards.shape[1], device=rewards.device, dtype=rewards.dtype)
    total = (discounts.unsqueeze(0) * survival * rewards).sum(dim=1)
    terminal_survival = (1.0 - hard_done.float()).prod(dim=1)
    return total + gamma ** rewards.shape[1] * terminal_survival * bootstrap


def value_quantile_bins(values: torch.Tensor, bins: int) -> torch.Tensor:
    """Assign equal-population critic-value quantiles, from low to high value."""
    count = values.numel()
    order = torch.argsort(values)
    ranks = torch.empty(count, dtype=torch.long, device=values.device)
    ranks[order] = torch.arange(count, device=values.device)
    return ranks * bins // count


def priority_probabilities(
    gradient_ema: torch.Tensor,
    uniform: float,
) -> torch.Tensor:
    """Value-bin sampling weights from learning progress and rollout gradient support."""
    bins = gradient_ema.numel()
    learning = 1.5 - torch.arange(bins, device=gradient_ema.device) / max(bins - 1, 1)
    finite = torch.isfinite(gradient_ema) & (gradient_ema > 0)
    safe = torch.where(finite, gradient_ema, torch.ones_like(gradient_ema))
    normalized = safe / safe.median().clamp(min=1e-8)
    support = learning * normalized.clamp(1.0 / 6.0, 6.0)
    probabilities = (1.0 - uniform) * support / support.mean().clamp(min=1e-8) + uniform
    return torch.nan_to_num(probabilities, nan=1.0, posinf=6.0, neginf=1.0).clamp(1.0 / 6.0, 6.0)


__all__ = [
    "cap_action_gradients",
    "failure_targets",
    "priority_probabilities",
    "real_value_targets",
    "value_quantile_bins",
]
