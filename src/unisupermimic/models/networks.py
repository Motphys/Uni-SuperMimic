"""Networks of the SuperMimic learner: running normalization, world model, goal-conditioned policy, critic."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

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
        self.inc_norm = RunningNorm(
            getattr(codec, "error_dim", self.out_dim), eps=1e-4, no_sync=no_sync
        )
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


def _position_encoding(length: int, dim: int, start: int) -> torch.Tensor:
    """Build fixed sine and cosine features for each token position."""
    positions = torch.arange(start, start + length, dtype=torch.float32).unsqueeze(-1)
    frequencies = 10000 ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    phase = positions * frequencies
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2).unsqueeze(0)


class _SwiGLU(nn.Module):
    """Pre-normalized gated feed-forward residual for one stream."""

    def __init__(self, dim: int, hidden_dim: int):
        """Build the gate, value and output projections."""
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Linear(dim, hidden_dim)
        self.value = nn.Linear(dim, hidden_dim)
        self.down = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Refine each token with a gated residual."""
        normalized = self.norm(x)
        return x + self.down(F.silu(self.gate(normalized)) * self.value(normalized))


class _JointAttention(nn.Module):
    """Self-attention over both streams with stream-specific projections."""

    def __init__(self, dim: int, heads: int):
        """Build query, key, value and output projections for each stream."""
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.ref_norm = nn.LayerNorm(dim)
        self.hist_norm = nn.LayerNorm(dim)
        self.ref_q = nn.Linear(dim, dim, bias=False)
        self.ref_k = nn.Linear(dim, dim, bias=False)
        self.ref_v = nn.Linear(dim, dim, bias=False)
        self.ref_out = nn.Linear(dim, dim, bias=False)
        self.hist_q = nn.Linear(dim, dim, bias=False)
        self.hist_k = nn.Linear(dim, dim, bias=False)
        self.hist_v = nn.Linear(dim, dim, bias=False)
        self.hist_out = nn.Linear(dim, dim, bias=False)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Split channels into attention heads."""
        return x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        reference: torch.Tensor,
        history: torch.Tensor,
        reference_position: torch.Tensor,
        history_position: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend jointly and return the two stream residuals."""
        ref = self.ref_norm(reference)
        hist = self.hist_norm(history)
        query = torch.cat(
            (self.ref_q(ref + reference_position), self.hist_q(hist + history_position)), 1
        )
        key = torch.cat(
            (self.ref_k(ref + reference_position), self.hist_k(hist + history_position)), 1
        )
        value = torch.cat((self.ref_v(ref), self.hist_v(hist)), 1)
        token_count = query.shape[1]
        query, key, value = (self._split_heads(item) for item in (query, key, value))
        weights = (query @ key.transpose(-2, -1)) * (self.head_dim**-0.5)
        attended = weights.softmax(dim=-1) @ value
        attended = attended.transpose(1, 2).reshape(query.shape[0], token_count, -1)
        ref_out, hist_out = attended.split((reference.shape[1], history.shape[1]), dim=1)
        return reference + self.ref_out(ref_out), history + self.hist_out(hist_out)


class JointTokenPolicy(nn.Module):
    """Joint attention over future-reference and observation-history tokens."""

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        *,
        goal_frames: int = 10,
        hist: int = 10,
        num_joints: int = 29,
        dim: int = 192,
        heads: int = 4,
        ff_dim: int = 512,
        amp_dtype: torch.dtype | None = None,
        no_sync: bool = False,
    ):
        """Build the two streams, joint attention block and action head."""
        super().__init__()
        self.amp_dtype = amp_dtype
        if goal_frames <= 0 or goal_dim <= 0 or goal_dim % goal_frames != 0:
            raise ValueError("JointTokenPolicy goal_dim must be divisible by goal_frames")
        if heads <= 0 or dim <= 0 or dim % heads != 0:
            raise ValueError("JointTokenPolicy dim must be divisible by heads")
        if dim % 2:
            raise ValueError("JointTokenPolicy needs an even dim for paired position features")
        self.goal_frames = goal_frames
        self.hist = hist
        self.goal_frame_dim = goal_dim // goal_frames
        self.obs_norm = RunningNorm(obs_dim, no_sync=no_sync)
        self.goal_norm = RunningNorm(goal_dim, no_sync=no_sync)
        self.ref_stem = nn.Linear(self.goal_frame_dim, dim)
        self.hist_stem = nn.Linear(obs_dim, dim)
        self.attention = _JointAttention(dim, heads)
        self.ref_ff = _SwiGLU(dim, ff_dim)
        self.hist_ff = _SwiGLU(dim, ff_dim)
        self.readout = nn.Linear((goal_frames + hist) * dim, dim)
        self.action = nn.Linear(dim, num_joints)
        self.register_buffer(
            "ref_position", _position_encoding(goal_frames, dim, 1), persistent=False
        )
        self.register_buffer(
            "hist_position", _position_encoding(hist, dim, 1 - hist), persistent=False
        )
        with torch.no_grad():
            self.action.weight.mul_(0.01)
            self.action.bias.zero_()

    def muon_parameters(self) -> list[nn.Parameter]:
        """The attention, feed-forward and readout weights optimized with Muon."""
        modules = (self.attention, self.ref_ff, self.hist_ff)
        weights = [
            cast(nn.Parameter, layer.weight)
            for module in modules
            for layer in module.modules()
            if isinstance(layer, nn.Linear)
        ]
        return [*weights, cast(nn.Parameter, self.readout.weight)]

    def _forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """Encode both streams and read out the action from all tokens."""
        reference = self.ref_stem(
            self.goal_norm(goal).reshape(-1, self.goal_frames, self.goal_frame_dim)
        )
        history = self.hist_stem(self.obs_norm(obs_hist))
        reference, history = self.attention(
            reference, history, self.ref_position, self.hist_position
        )
        reference = self.ref_ff(reference)
        history = self.hist_ff(history)
        features = torch.cat((history.flatten(1), reference.flatten(1)), dim=-1)
        return self.action(F.silu(self.readout(features)))

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor | None) -> torch.Tensor:
        """Predict actions from the two token streams."""
        assert goal is not None
        if self.amp_dtype is None or obs_hist.device.type not in ("cuda", "mps"):
            return self._forward(obs_hist, goal)
        with torch.autocast(obs_hist.device.type, dtype=self.amp_dtype):
            return self._forward(obs_hist, goal).float()

    def update_normalizers(self, obs: torch.Tensor, goal: torch.Tensor | None) -> None:
        """Fold real observations and reference goals into the input statistics."""
        assert goal is not None
        self.obs_norm.update(obs)
        self.goal_norm.update(goal)


class FactoredCritic(nn.Module):
    """Alive-return and failure-probability heads over privileged state features."""

    def __init__(
        self,
        in_dim: int,
        hidden: Sequence[int] = (512, 512, 256),
        *,
        amp_dtype: torch.dtype | None = None,
        no_sync: bool = False,
    ):
        super().__init__()
        self.net = mlp(in_dim, hidden, 2)
        self.norm = RunningNorm(in_dim, no_sync=no_sync)
        self.amp_dtype = amp_dtype
        self.max_value: float | None = None

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.net, self.norm(x), self.amp_dtype)

    def heads(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.logits(x)
        return F.softplus(logits[..., 0]), torch.sigmoid(logits[..., 1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alive, failure = self.heads(x)
        value = (1.0 - failure) * alive
        return value if self.max_value is None else value.clamp(max=self.max_value)

    def update_normalizer(self, x: torch.Tensor) -> None:
        self.norm.update(x)


class InverseDynamicsPrior(nn.Module):
    """Normalized residual inverse-dynamics model with a zero-initialized output."""

    def __init__(self, in_dim: int, action_dim: int, *, no_sync: bool = False):
        super().__init__()
        self.net = mlp(in_dim, (512, 256), action_dim)
        output = self.net[-1]
        assert isinstance(output, nn.Linear)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        self.norm = RunningNorm(in_dim, no_sync=no_sync)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.net(self.norm(x)), -2.0, 2.0)

    def update_normalizer(self, x: torch.Tensor) -> None:
        self.norm.update(x)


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


__all__ = [
    "Critic",
    "FactoredCritic",
    "InverseDynamicsPrior",
    "JointTokenPolicy",
    "Policy",
    "RunningNorm",
    "WorldModel",
    "mlp",
    "run_mlp",
]
