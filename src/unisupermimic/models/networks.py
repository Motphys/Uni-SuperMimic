"""Networks of the SuperMimic learner: running normalization, world model, goal-conditioned policy, critic."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from unisupermimic.contracts.codec import StateCodec


def mlp(
    in_dim: int,
    hidden: Sequence[int],
    out_dim: int,
    act: type[nn.Module] = nn.ELU,
    layer_norm: bool = False,
) -> nn.Sequential:
    """A Linear/activation stack with an output layer; optional LayerNorm after each hidden layer."""
    layers: list[nn.Module] = []
    dim = in_dim
    for hidden_dim in hidden:
        layers.append(nn.Linear(dim, hidden_dim))
        if layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(act())
        dim = hidden_dim
    layers.append(nn.Linear(dim, out_dim))
    return nn.Sequential(*layers)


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


def run_mlp(net: nn.Module, x: torch.Tensor, amp_dtype: torch.dtype | None) -> torch.Tensor:
    """Run an MLP under optional autocast, returning fp32 for state arithmetic."""
    if amp_dtype is None:
        return net(x)
    device_type = x.device.type
    if device_type not in ("cuda", "mps"):
        return net(x)
    with torch.autocast(device_type, dtype=amp_dtype):
        return net(x).float()


class WorldModel(nn.Module):
    """Predict state increments in the layout of ``codec`` and integrate them in fp32.

    The input is ``codec.features(state) || action || normalized context``; the
    output layer is zero-initialized, denormalized by ``out_norm`` and handed to
    ``codec.integrate``. Whether the output is a plain increment or a structured
    (semi-implicit) target is the codec's decision.
    """

    def __init__(
        self,
        codec: StateCodec,
        context_dim: int,
        hidden: Sequence[int] = (2048, 2048, 2048),
        *,
        amp_dtype: torch.dtype | None = None,
        no_sync: bool = False,
    ):
        """Build the zero-initialized output MLP and its three normalizers from the codec's widths."""
        super().__init__()
        self.codec = codec
        self.context_dim = context_dim
        self.in_dim = codec.feature_dim + codec.action_dim + context_dim
        self.out_dim = codec.increment_dim
        self.net = mlp(self.in_dim, hidden, self.out_dim, act=nn.SiLU, layer_norm=True)
        output = self.net[-1]
        assert isinstance(output, nn.Linear)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        self.in_norm = RunningNorm(self.in_dim, no_sync=no_sync)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4, no_sync=no_sync)
        # Plain state-increment statistics remain the error scale even when the
        # network output changes to velocity increments plus position residuals.
        self.inc_norm = RunningNorm(self.out_dim, eps=1e-4, no_sync=no_sync)
        self.amp_dtype = amp_dtype

    @property
    def muon_modules(self) -> tuple[nn.Module, ...]:
        """Modules whose hidden Linear weights the Muon optimizer takes."""
        return (self.net,)

    def inputs(
        self, state: Any, action: torch.Tensor, normalized_context: torch.Tensor | None
    ) -> torch.Tensor:
        """The world-model input: ``codec features || action || normalized context``.

        ``normalized_context`` is ``None`` for a task without a context.
        """
        features_action = (self.codec.features(state), action)
        if normalized_context is None:
            return torch.cat(features_action, -1)
        return torch.cat((*features_action, normalized_context), -1)

    def step(
        self,
        state: Any,
        action: torch.Tensor,
        normalized_context: torch.Tensor | None,
    ) -> Any:
        """Predict one increment for the transition and integrate it with the codec."""
        prediction = run_mlp(
            self.net,
            self.in_norm(self.inputs(state, action, normalized_context)),
            self.amp_dtype,
        )
        increment = prediction * self.out_norm.std() + self.out_norm.mean
        return self.codec.integrate(state, increment, action)


class Policy(nn.Module):
    """Encode a goal and decode it together with an observation history.

    With ``goal_dim`` 0 there is no goal encoder and the decoder reads the
    observation history alone.
    """

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        action_dim: int,
        hist: int = 10,
        z_dim: int = 32,
        hidden: Sequence[int] = (2048, 1024, 512, 256),
        *,
        amp_dtype: torch.dtype | None = None,
        no_sync: bool = False,
    ):
        """Build the goal encoder and the history decoder (output layer scaled to 0.01)."""
        super().__init__()
        if goal_dim < 0:
            raise ValueError(f"Policy goal_dim must be non-negative, got {goal_dim}")
        self.hist = hist
        self.enc: nn.Module | None = mlp(goal_dim, hidden, z_dim) if goal_dim else None
        latent_dim = z_dim if goal_dim else 0
        self.dec = mlp(latent_dim + obs_dim * hist, hidden, action_dim)
        output = self.dec[-1]
        assert isinstance(output, nn.Linear)
        with torch.no_grad():
            output.weight.mul_(0.01)
            output.bias.zero_()
        self.obs_norm = RunningNorm(obs_dim, no_sync=no_sync)
        self.goal_norm: RunningNorm | None = (
            RunningNorm(goal_dim, no_sync=no_sync) if goal_dim else None
        )
        self.amp_dtype = amp_dtype

    @property
    def muon_modules(self) -> tuple[nn.Module, ...]:
        """Modules whose hidden Linear weights the Muon optimizer takes."""
        return tuple(module for module in (self.enc, self.dec) if module is not None)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor | None) -> torch.Tensor:
        """Consume ``(batch, hist, obs_dim)`` observations, newest last."""
        if self.enc is None or self.goal_norm is None:
            return run_mlp(self.dec, self.obs_norm(obs_hist).flatten(-2), self.amp_dtype)
        assert goal is not None
        latent = torch.tanh(run_mlp(self.enc, self.goal_norm(goal), self.amp_dtype))
        obs = self.obs_norm(obs_hist).flatten(-2)
        return run_mlp(self.dec, torch.cat((latent, obs), -1), self.amp_dtype)

    def update_normalizers(self, obs: torch.Tensor, goal: torch.Tensor | None) -> None:
        """Fold real observations and goals into the input normalizers."""
        self.obs_norm.update(obs)
        if self.goal_norm is not None:
            assert goal is not None
            self.goal_norm.update(goal)


class Critic(nn.Module):
    """A normalized MLP value function over the task's critic features."""

    def __init__(
        self,
        in_dim: int,
        hidden: Sequence[int] = (256, 128),
        *,
        amp_dtype: torch.dtype | None = None,
        no_sync: bool = False,
    ):
        """Build the value MLP and its input normalizer."""
        super().__init__()
        self.net = mlp(in_dim, hidden, 1)
        self.norm = RunningNorm(in_dim, no_sync=no_sync)
        self.amp_dtype = amp_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The value of each feature row."""
        return run_mlp(self.net, self.norm(x), self.amp_dtype).squeeze(-1)

    def update_normalizer(self, x: torch.Tensor) -> None:
        """Fold a batch of features into the input normalizer."""
        self.norm.update(x)


__all__ = ["Critic", "Policy", "RunningNorm", "WorldModel", "mlp", "run_mlp"]
