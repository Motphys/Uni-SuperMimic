"""Algorithm-independent runtime pieces for tensor-native training loops.

The objects here know nothing about SuperMimic's networks or update rule. A
downstream learner can reuse the CUDA-graph runtime, no-sync normalization,
exploration processes and device-resident learning-rate schedule independently
of :class:`unisupermimic.SuperMimicLearner`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from unisupermimic.training.graphs import (
        CapturedUpdate,
        ReplayGuard,
        capture_stream,
        cumprod_without_host_sync,
        is_rocm,
        over_rocm_node_budget,
        rocm_graph_node_count,
        snapshot_tensors,
    )


def set_lr(optimizer: torch.optim.Optimizer, value: float) -> None:
    """Set every parameter group's rate without replacing a device-rate tensor.

    Capturable optimizers read their learning rate from device memory. Filling
    an existing tensor keeps that address stable across CUDA-graph captures;
    ordinary float groups retain their usual eager behavior.
    """
    for group in optimizer.param_groups:
        learning_rate = group["lr"]
        if isinstance(learning_rate, torch.Tensor):
            learning_rate.fill_(value)
        else:
            group["lr"] = value


class RunningNorm(nn.Module):
    """Running mean and variance, frozen once ``max_count`` is reached.

    ``no_sync`` keeps the freeze test and the buffer update on the device
    (``torch.where``) instead of a host-side ``if``, so an update never
    synchronizes with the host; required inside captured CUDA graphs.
    """

    def __init__(
        self, dim: int, max_count: float = 2e8, eps: float = 1e-2, *, no_sync: bool = False
    ):
        """Create zero-mean, unit-variance, zero-count buffers."""
        super().__init__()
        self.mean: torch.Tensor
        self.var: torch.Tensor
        self.count: torch.Tensor
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count = max_count
        self.eps = eps
        self.no_sync = no_sync

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Fold a batch's statistics into the running moments."""
        x = x.reshape(-1, x.shape[-1]).float()
        if not self.no_sync and self.count >= self.max_count:
            return
        batch_count = x.shape[0]
        batch_mean = x.mean(0)
        batch_var = x.var(0, unbiased=False)
        total = self.count + batch_count
        delta = batch_mean - self.mean
        mean = self.mean + delta * batch_count / total
        var = (
            self.var * self.count
            + batch_var * batch_count
            + delta**2 * self.count * batch_count / total
        ) / total
        if self.no_sync:
            live = self.count < self.max_count
            self.mean.copy_(torch.where(live, mean, self.mean))
            self.var.copy_(torch.where(live, var, self.var))
            self.count.copy_(torch.where(live, total, self.count))
        else:
            self.mean.copy_(mean)
            self.var.copy_(var)
            self.count.copy_(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standardize ``x`` with the running moments."""
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self) -> torch.Tensor:
        """The running standard deviation with the epsilon floor."""
        return torch.sqrt(self.var + self.eps**2)


class Exploration(Protocol):
    """Stateful exploration on an actor's output, before clipping and dynamics.

    An object declaring ``uses_aux = True`` is called with
    ``(actor_output, aux)`` instead of only the actor output.
    """

    def reset_rows(self, fresh: torch.Tensor) -> None:
        """Restart the process on rows where ``fresh`` is true."""
        ...

    def __call__(self, actor_output: torch.Tensor) -> torch.Tensor:
        """Return the exploratory actor output."""
        ...


class Gaussian(nn.Module):
    """Independent Gaussian exploration with standard deviation ``std``."""

    def __init__(self, std: float):
        """Store the non-negative standard deviation."""
        super().__init__()
        if std < 0.0:
            raise ValueError(f"Gaussian std must be non-negative, got {std}")
        self.std = std

    def reset_rows(self, fresh: torch.Tensor) -> None:
        """Do nothing: independent noise has no cross-step state."""
        del fresh

    def forward(self, actor_output: torch.Tensor) -> torch.Tensor:
        """Add a fresh normal draw from torch's global generator."""
        return actor_output + self.std * torch.randn_like(actor_output)


class AR1(nn.Module):
    """Stationary AR(1) Gaussian exploration with a device-resident state.

    ``scale`` broadcasts over the action: use a scalar, one value per joint, or
    one value per environment and joint. The state is allocated by the first
    eager call and then keeps its address for CUDA-graph capture.
    """

    def __init__(self, rho: float, scale: float | torch.Tensor):
        """Set the correlation and stationary standard deviation."""
        super().__init__()
        if not 0.0 <= rho < 1.0:
            raise ValueError(f"AR1 rho must be in [0, 1), got {rho}")
        self.rho = rho
        self.scale: torch.Tensor
        self.state: torch.Tensor
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32).clone())
        self.register_buffer("state", torch.zeros(0))

    def reset_rows(self, fresh: torch.Tensor) -> None:
        """Zero the selected rows without reading the device on the host."""
        if self.state.numel() == 0:
            return
        shape = (fresh.shape[0],) + (1,) * (self.state.ndim - 1)
        self.state.copy_(torch.where(fresh.reshape(shape), 0.0, self.state))

    def forward(self, actor_output: torch.Tensor) -> torch.Tensor:
        """Advance the process and add it to the actor output."""
        if self.state.numel() == 0:
            self.state.resize_as_(actor_output).zero_()
        noise = torch.randn_like(actor_output)
        scale = self.scale.to(device=actor_output.device, dtype=actor_output.dtype)
        self.state.copy_(self.rho * self.state + (1.0 - self.rho**2) ** 0.5 * scale * noise)
        return actor_output + self.state

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Restore a lazily allocated process state at its checkpointed shape."""
        saved = state_dict.get("state")
        if saved is not None and self.state.shape != saved.shape:
            self.state.resize_(saved.shape).zero_()
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


def __getattr__(name: str) -> Any:
    """Resolve graph helpers lazily so importing normalization has no training-cycle import."""
    graph_names = {
        "CapturedUpdate",
        "ReplayGuard",
        "capture_stream",
        "cumprod_without_host_sync",
        "is_rocm",
        "over_rocm_node_budget",
        "rocm_graph_node_count",
        "snapshot_tensors",
    }
    if name not in graph_names:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from unisupermimic.training import graphs

    return getattr(graphs, name)


__all__ = [
    "AR1",
    "CapturedUpdate",
    "Exploration",
    "Gaussian",
    "ReplayGuard",
    "RunningNorm",
    "capture_stream",
    "cumprod_without_host_sync",
    "is_rocm",
    "over_rocm_node_budget",
    "rocm_graph_node_count",
    "set_lr",
    "snapshot_tensors",
]
