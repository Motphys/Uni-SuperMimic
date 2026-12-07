"""First-order-gradient-fidelity tensor operations and schedules."""

from __future__ import annotations

import torch

from tests.fakes import FakeEnv, make_config, make_learner
from unisupermimic.models.networks import FactoredCritic
from unisupermimic.training.fidelity import (
    cap_action_gradients,
    failure_targets,
    priority_probabilities,
    real_value_targets,
    value_quantile_bins,
)


def test_median_action_cap_preserves_nominal_rows_and_limits_outliers() -> None:
    action = torch.tensor([[1.0, 0.0], [0.0, 2.0], [6.0, 8.0]], requires_grad=True)
    capped = cap_action_gradients(action, 1.0)
    torch.testing.assert_close(capped, action)
    (capped * action.detach()).sum().backward()
    assert action.grad is not None
    torch.testing.assert_close(action.grad.norm(dim=-1), torch.tensor([1.0, 2.0, 2.0]))


def test_failure_targets_stop_at_hard_done_and_mask_truncation() -> None:
    hard = torch.tensor([[False, True, False]], dtype=torch.bool)
    truncated = torch.tensor([[False, False, True]], dtype=torch.bool)
    target, valid = failure_targets(hard, truncated, torch.tensor([0.25]), 0.5)
    torch.testing.assert_close(target, torch.tensor([[0.5, 1.0, 0.125]]))
    assert not valid.item()


def test_real_value_targets_use_rewards_survival_and_bootstrap() -> None:
    rewards = torch.tensor([[1.0, 2.0, 4.0]])
    hard = torch.tensor([[False, True, False]], dtype=torch.bool)
    target = real_value_targets(rewards, hard, torch.tensor([10.0]), 0.5)
    torch.testing.assert_close(target, torch.tensor([2.0]))
    alive = real_value_targets(
        torch.zeros_like(rewards), torch.zeros_like(hard), torch.tensor([10.0]), 0.5
    )
    torch.testing.assert_close(alive, torch.tensor([1.25]))


def test_value_quantiles_and_priorities_have_expected_shape_and_mass() -> None:
    bins = value_quantile_bins(torch.tensor([4.0, 1.0, 3.0, 2.0]), 2)
    assert bins.tolist() == [1, 0, 1, 0]
    probabilities = priority_probabilities(torch.tensor([1.0, 100.0]), 0.25)
    assert probabilities.shape == (2,)
    assert (probabilities > 0).all()
    assert probabilities[1] > probabilities[0]
    nonfinite = priority_probabilities(torch.tensor([torch.nan, torch.inf]), 0.25)
    assert torch.isfinite(nonfinite).all()
    assert (nonfinite > 0).all()


def test_factored_critic_respects_physical_value_bound() -> None:
    critic = FactoredCritic(3, (4,), amp_dtype=None)
    with torch.no_grad():
        output = critic.net[-1]
        output.weight.zero_()
        output.bias.copy_(torch.tensor([100.0, 0.0]))
    critic.max_value = 2.0
    value = critic(torch.zeros(5, 3))
    assert (value > 0).all()
    assert (value <= 2.0).all()


def test_delayed_cosine_schedule_has_paper_endpoints(tmp_path) -> None:
    learner = make_learner(
        FakeEnv(),
        make_config(lr=4e-4, lr_anneal_start=8, lr_decay_iters=20, lr_min=1e-4),
        tmp_path,
    )
    assert learner.lr_at(0) == 4e-4
    assert learner.lr_at(8) == 4e-4
    assert learner.lr_at(14) == 2.5e-4
    assert learner.lr_at(20) == 1e-4
