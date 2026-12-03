"""Mixed Muon/Adam optimizer for SuperMimic networks.

Muon on the hidden weight matrices of the given modules, Adam on every other
parameter (first and last layers, biases, normalizers, vectors). Muon uses the
``match_rms_adamw`` learning-rate adjustment so that it reuses the Adam
learning rate and schedule.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

# The Newton-Schulz iteration and the learning-rate adjustment below follow
# PyTorch's ``torch.optim.Muon`` (BSD-3-Clause; see LICENSES/BSD-3-PyTorch.txt).
MUON_MOMENTUM = 0.95
MUON_NESTEROV = True
NS_COEFFICIENTS = (3.4445, -4.775, 2.0315)
NS_EPS = 1e-7
NS_STEPS = 5


def _linear_layers(module: nn.Module) -> list[nn.Linear]:
    """The ``nn.Linear`` layers of a module, in module order."""
    return [layer for layer in module.modules() if isinstance(layer, nn.Linear)]


def _descent_scale(lr: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """Return the signed, ``match_rms_adamw``-adjusted learning rate of one weight matrix.

    ``0.2 * sqrt(max(rows, cols))`` makes the RMS of the orthogonalized update
    match AdamW's, so Muon reuses the Adam learning rate; the sign makes the step
    descend.
    """
    return lr * (-0.2 * math.sqrt(max(shape[0], shape[1])))


def _newton_schulz(
    grad: torch.Tensor, coefficients: tuple[float, float, float], steps: int, eps: float
) -> torch.Tensor:
    """Return the orthogonalized ``grad`` (its zeroth matrix power) in bfloat16."""
    a, b, c = coefficients
    ortho_grad = grad.bfloat16()
    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    ortho_grad.div_(ortho_grad.norm().clamp(min=eps))
    for _ in range(steps):
        gram_matrix = ortho_grad @ ortho_grad.T
        gram_update = torch.addmm(gram_matrix, gram_matrix, gram_matrix, beta=b, alpha=c)
        ortho_grad = torch.addmm(ortho_grad, gram_update, ortho_grad, beta=a)
    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    return ortho_grad


class MuonAdam:
    """Use Muon for the hidden Linear weights of ``muon_modules`` and Adam for the rest of ``model``.

    ``capturable`` is for callers that capture the optimizer step in a CUDA
    graph: the learning rates then live in device tensors (``learning_rates``,
    written by :meth:`set_lr`) so a replay reads the current value. Otherwise
    the Adam groups carry a Python float. Both paths apply the same update.
    """

    def __init__(
        self,
        model: nn.Module,
        muon_modules: Sequence[nn.Module],
        *,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.95),
        fused: bool = True,
        capturable: bool = False,
        muon_parameters: Sequence[nn.Parameter] | None = None,
    ) -> None:
        """Split ``model``'s parameters: Muon for the hidden Linear weights, Adam for the rest."""
        hidden = (
            {id(parameter) for parameter in muon_parameters}
            if muon_parameters is not None
            else {
                id(layer.weight)
                for module in muon_modules
                for layer in _linear_layers(module)[1:-1]
            }
        )
        self.muon_parameters = [
            parameter for parameter in model.parameters() if id(parameter) in hidden
        ]
        adam_parameters = [
            parameter
            for parameter in model.parameters()
            if id(parameter) not in hidden and parameter.requires_grad
        ]
        if not self.muon_parameters:
            raise ValueError("MuonAdam requires at least one hidden Linear weight matrix")
        self.capturable = capturable
        self.momentum = [
            torch.zeros_like(parameter, memory_format=torch.preserve_format)
            for parameter in self.muon_parameters
        ]
        if capturable:
            device = self.muon_parameters[0].device
            # float64 for Muon: the stock step scales by a double, so the device
            # product has to be rounded from double as well. Adam takes a float32 rate.
            self.muon_lr = torch.tensor(float(lr), dtype=torch.float64, device=device)
            self.adam_lr = torch.tensor(float(lr), dtype=torch.float32, device=device)
            self.adam = torch.optim.Adam(
                adam_parameters, lr=self.adam_lr, betas=betas, fused=True, capturable=True
            )
        else:
            self.muon_lr = torch.tensor(float(lr), dtype=torch.float64)
            self.adam = torch.optim.Adam(adam_parameters, lr=lr, betas=betas, fused=fused)

    @property
    def param_groups(self) -> list[dict]:
        """Return the Muon group followed by the live Adam param groups."""
        muon_group: dict[str, Any] = {
            "params": self.muon_parameters,
            "lr": self.muon_lr,
            "momentum": MUON_MOMENTUM,
            "nesterov": MUON_NESTEROV,
        }
        return [muon_group, *self.adam.param_groups]

    @property
    def learning_rates(self) -> list[torch.Tensor] | None:
        """The device learning-rate tensors when ``capturable``, else ``None``."""
        if not self.capturable:
            return None
        return [self.muon_lr, self.adam_lr]

    def set_lr(self, learning_rate: float) -> None:
        """Set the learning rate of both parts.

        ``capturable`` fills the device tensors in place (a captured step reads
        them); otherwise the float is re-bound on the Adam param groups.
        """
        if self.capturable:
            self.muon_lr.fill_(learning_rate)
            self.adam_lr.fill_(learning_rate)
            return
        self.muon_lr.fill_(learning_rate)
        for group in self.adam.param_groups:
            group["lr"] = learning_rate

    def state_tensors(self) -> list[torch.Tensor]:
        """The optimizer state a step reads and writes: Muon momentum, Adam moments and step
        counters, plus the device learning rates when ``capturable``.

        For a caller that snapshots an optimizer around a CUDA graph capture.
        """
        tensors = list(self.momentum)
        tensors += [
            value
            for state in self.adam.state.values()
            for value in state.values()
            if isinstance(value, torch.Tensor)
        ]
        return tensors + (self.learning_rates or [])

    @property
    def defaults(self) -> dict:
        """Expose defaults for lightweight optimizer introspection."""
        return {"momentum": MUON_MOMENTUM, "nesterov": MUON_NESTEROV, **self.adam.defaults}

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear the gradients of both parts."""
        for parameter in self.muon_parameters:
            if parameter.grad is None:
                continue
            if set_to_none:
                parameter.grad = None
            else:
                parameter.grad.zero_()
        self.adam.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self) -> None:
        """Apply the Muon and the Adam step."""
        for parameter, buffer in zip(self.muon_parameters, self.momentum, strict=True):
            if parameter.grad is None:
                continue
            buffer.lerp_(parameter.grad, 1 - MUON_MOMENTUM)
            update = parameter.grad.lerp(buffer, MUON_MOMENTUM) if MUON_NESTEROV else buffer
            update = _newton_schulz(update, NS_COEFFICIENTS, NS_STEPS, NS_EPS)
            # ``p.add_(update, alpha=a)`` is one fused multiply-add on the device
            # (rounding once); ``p + update * a`` as two ops rounds twice and drifts
            # by one ulp on ~0.3% of the elements. ``addcmul_`` is the same FMA with
            # a scale read from device memory, and the float64 product rounds to the
            # float the stock step converts its Python scalar to.
            scale = _descent_scale(self.muon_lr, parameter.shape).to(parameter.dtype)
            parameter.addcmul_(update.to(parameter.dtype), scale)
        self.adam.step()

    def state_dict(self) -> dict:
        """The Muon momentum buffers and the Adam state."""
        return {"momentum": list(self.momentum), "adam": self.adam.state_dict()}

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore both parts in place and keep this optimizer's capturable mode."""
        momentum = state_dict["momentum"]
        if len(momentum) != len(self.momentum):
            raise ValueError(
                f"MuonAdam momentum state holds {len(momentum)} buffers, expected {len(self.momentum)}"
            )
        for buffer, saved in zip(self.momentum, momentum, strict=True):
            buffer.copy_(saved)
        self.adam.load_state_dict(state_dict["adam"])
        # ``Optimizer.load_state_dict`` installs the saved param groups wholesale. A
        # checkpoint saved without ``capturable`` carries a float learning rate and
        # ``capturable=False``; a captured step needs it to stay ``capturable`` (and
        # the stock fused kernel would read a float as a pointer the other way
        # round), so both are put back after every load.
        for group in self.adam.param_groups:
            group["capturable"] = self.capturable
            if self.capturable:
                group["fused"] = True
                self.adam_lr.fill_(float(group["lr"]))
                group["lr"] = self.adam_lr
            elif isinstance(group["lr"], torch.Tensor):
                group["lr"] = float(group["lr"].item())


__all__ = ["MuonAdam"]
