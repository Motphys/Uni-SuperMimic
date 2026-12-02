"""MuonAdam: the Muon/Adam split, parity with torch's Muon, the capturable path, checkpoints."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from unisupermimic import MuonAdam, mlp

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
has_torch_muon = hasattr(torch.optim, "Muon")


def _net() -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(10, 24),
        nn.LayerNorm(24),
        nn.SiLU(),
        nn.Linear(24, 24),
        nn.SiLU(),
        nn.Linear(24, 24),
        nn.SiLU(),
        nn.Linear(24, 4),
    )


def _hidden(modules) -> set[int]:
    weights: set[int] = set()
    for module in modules:
        linears = [layer for layer in module.modules() if isinstance(layer, nn.Linear)]
        weights.update(id(layer.weight) for layer in linears[1:-1])
    return weights


def test_muon_takes_the_hidden_linear_weights_of_the_given_modules() -> None:
    net = _net()
    optimizer = MuonAdam(net, [net], lr=1e-3, fused=False)

    hidden = {id(net[3].weight), id(net[5].weight)}
    assert {id(parameter) for parameter in optimizer.muon_parameters} == hidden
    # Everything else that trains is on Adam.
    assert {id(p) for p in optimizer.adam.param_groups[0]["params"]} == {
        id(parameter) for parameter in net.parameters()
    } - hidden
    assert optimizer.defaults["momentum"] == 0.95 and optimizer.defaults["nesterov"] is True
    assert optimizer.defaults["betas"] == (0.9, 0.95)
    assert optimizer.learning_rates is None


def test_muon_scope_follows_each_module_separately() -> None:
    # A policy: encoder and decoder each keep their first and last layer on Adam.
    class Policy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = mlp(7, (8, 8), 3)
            self.dec = mlp(3, (8, 8), 2)

    policy = Policy()
    optimizer = MuonAdam(policy, [policy.enc, policy.dec], lr=1e-3, fused=False)

    hidden = {id(policy.enc[2].weight), id(policy.dec[2].weight)}
    assert {id(parameter) for parameter in optimizer.muon_parameters} == hidden
    assert id(policy.enc[0].weight) not in hidden and id(policy.enc[-1].weight) not in hidden
    assert id(policy.dec[0].weight) not in hidden and id(policy.dec[-1].weight) not in hidden


def test_muon_requires_a_hidden_matrix() -> None:
    linear = nn.Linear(3, 4)
    with pytest.raises(ValueError, match="at least one hidden Linear"):
        MuonAdam(linear, [linear], lr=1e-3, fused=False)


def _reference(net: nn.Module, muon_modules, lr: float, fused: bool):
    """torch's own Muon on the same hidden weights and Adam on the rest."""
    hidden = _hidden(muon_modules)
    muon_parameters = [p for p in net.parameters() if id(p) in hidden]
    adam_parameters = [p for p in net.parameters() if id(p) not in hidden]
    return (
        torch.optim.Muon(muon_parameters, lr=lr, weight_decay=0.0, adjust_lr_fn="match_rms_adamw"),
        torch.optim.Adam(adam_parameters, lr=lr, betas=(0.9, 0.95), fused=fused),
    )


def _gradients(seed: int, net: nn.Module) -> list[torch.Tensor]:
    torch.manual_seed(seed)
    return [torch.randn_like(parameter) for parameter in net.parameters()]


def _assert_bitwise(actual: nn.Module, expected: nn.Module) -> None:
    for value, reference in zip(actual.parameters(), expected.parameters(), strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


@pytest.mark.skipif(not has_torch_muon, reason="torch has no Muon optimizer")
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_matches_torch_muon_and_adam_bitwise(device) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    net = _net().to(device)
    reference = copy.deepcopy(net)
    fused = device == "cuda"
    optimizer = MuonAdam(net, [net], lr=1e-3, fused=fused)
    stock_muon, stock_adam = _reference(reference, [reference], lr=1e-3, fused=fused)

    for seed in range(20):  # Adam's bias correction changes at every one of these steps
        if seed == 12:
            optimizer.set_lr(2e-4)
            for group in stock_muon.param_groups + stock_adam.param_groups:
                group["lr"] = 2e-4
        for parameter, mirror, gradient in zip(
            net.parameters(), reference.parameters(), _gradients(seed, net), strict=True
        ):
            parameter.grad, mirror.grad = gradient.clone(), gradient.clone()
        optimizer.step()
        stock_muon.step()
        stock_adam.step()
        _assert_bitwise(net, reference)

    # The momentum buffers are the stock optimizer's, in parameter order.
    stock_buffers = [state["momentum_buffer"] for state in stock_muon.state.values()]
    for buffer, stock in zip(optimizer.momentum, stock_buffers, strict=True):
        torch.testing.assert_close(buffer, stock, rtol=0, atol=0)
    optimizer.set_lr(5e-4)
    assert float(optimizer.muon_lr) == 5e-4
    assert optimizer.adam.param_groups[0]["lr"] == 5e-4


@needs_cuda
def test_capturable_path_is_the_eager_step_bitwise_and_swaps_checkpoints() -> None:
    """``capturable`` only moves the learning rates into device tensors for a CUDA graph:
    every update is the eager one bit for bit, and either kind of checkpoint loads into
    either kind of optimizer."""
    torch.manual_seed(0)
    eager_net = _net().cuda()
    capturable_net = copy.deepcopy(eager_net)
    eager = MuonAdam(eager_net, [eager_net], lr=1e-3, fused=True)
    capturable = MuonAdam(capturable_net, [capturable_net], lr=1e-3, fused=True, capturable=True)
    assert eager.learning_rates is None

    def step(seed: int, rate: float) -> None:
        for net, optimizer in ((eager_net, eager), (capturable_net, capturable)):
            optimizer.set_lr(rate)
            torch.manual_seed(seed)
            for parameter in net.parameters():
                parameter.grad = torch.randn_like(parameter)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()

    def assert_bitwise() -> None:
        _assert_bitwise(capturable_net, eager_net)
        for buffer, reference in zip(capturable.momentum, eager.momentum, strict=True):
            torch.testing.assert_close(buffer, reference, rtol=0, atol=0)
        for (_, reference_state), (_, value_state) in zip(
            eager.adam.state.items(), capturable.adam.state.items(), strict=True
        ):
            for key in reference_state:
                torch.testing.assert_close(value_state[key], reference_state[key], rtol=0, atol=0)

    for seed in range(200):
        step(seed, 1e-3 if seed < 150 else 5e-4)
        assert_bitwise()
    muon_lr, adam_lr = capturable.learning_rates
    assert muon_lr.dtype == torch.float64 and muon_lr.item() == 5e-4
    assert adam_lr.dtype == torch.float32 and adam_lr.item() == pytest.approx(5e-4)
    assert capturable.param_groups[0]["lr"] is muon_lr
    assert capturable.adam.param_groups[0]["lr"] is adam_lr

    eager_checkpoint, capturable_checkpoint = eager.state_dict(), capturable.state_dict()
    eager.load_state_dict(capturable_checkpoint)
    capturable.load_state_dict(eager_checkpoint)
    # The eager optimizer is back on a float Adam rate; the capturable one on its own
    # tensors, and its Adam group stays capturable whatever the checkpoint carried.
    assert isinstance(eager.adam.param_groups[0]["lr"], float)
    assert eager.adam.param_groups[0]["lr"] == pytest.approx(5e-4)
    assert eager.adam.param_groups[0]["capturable"] is False
    assert capturable.adam.param_groups[0]["lr"] is adam_lr
    assert capturable.adam.param_groups[0]["capturable"] is True
    for seed in range(200, 220):
        step(seed, 2e-4)
        assert_bitwise()


def test_checkpoint_roundtrip_restores_the_step() -> None:
    net = _net()
    optimizer = MuonAdam(net, [net], lr=1e-3, fused=False)
    for seed in range(3):
        for parameter, gradient in zip(net.parameters(), _gradients(seed, net), strict=True):
            parameter.grad = gradient
        optimizer.step()
    # ``state_dict`` aliases the live tensors, as torch's does: serialize a copy.
    saved = copy.deepcopy(optimizer.state_dict())
    saved_net = copy.deepcopy(net.state_dict())
    for parameter, gradient in zip(net.parameters(), _gradients(99, net), strict=True):
        parameter.grad = gradient
    optimizer.step()

    restored = _net()
    restored_optimizer = MuonAdam(restored, [restored], lr=1e-3, fused=False)
    restored.load_state_dict(saved_net)
    restored_optimizer.load_state_dict(saved)
    # The momentum buffers are written in place: a graph bound to them stays valid.
    pointers = [buffer.data_ptr() for buffer in restored_optimizer.momentum]
    restored_optimizer.load_state_dict(copy.deepcopy(saved))
    assert pointers == [buffer.data_ptr() for buffer in restored_optimizer.momentum]
    for parameter, gradient in zip(restored.parameters(), _gradients(99, net), strict=True):
        parameter.grad = gradient
    restored_optimizer.step()
    _assert_bitwise(restored, net)
    with pytest.raises(ValueError, match="momentum state holds"):
        restored_optimizer.load_state_dict({"momentum": [], "adam": saved["adam"]})


def test_zero_grad_and_state_tensors() -> None:
    net = _net()
    optimizer = MuonAdam(net, [net], lr=1e-3, fused=False)
    for parameter, gradient in zip(net.parameters(), _gradients(1, net), strict=True):
        parameter.grad = gradient
    assert len(optimizer.state_tensors()) == len(optimizer.muon_parameters)

    optimizer.zero_grad(set_to_none=False)

    assert all(parameter.grad is not None for parameter in net.parameters())
    assert all(torch.count_nonzero(parameter.grad) == 0 for parameter in net.parameters())
    optimizer.zero_grad()
    assert all(parameter.grad is None for parameter in net.parameters())
