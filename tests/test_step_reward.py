"""Per-step imagined rewards are numerically equivalent to the batched path."""

from __future__ import annotations

import pytest
import torch

from tests.fakes import FakeEnv, FakeMdp, LinearActor, eager_config, make_learner
from unisupermimic import SuperMimicLearner


class _AuxiliaryActor(LinearActor):
    """A per-row auxiliary loss on every actor forward in the imagination."""

    def __init__(self) -> None:
        super().__init__()
        self.aux_weight = torch.nn.Parameter(torch.tensor(0.2))
        self.forward_losses: list[torch.Tensor] = []

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor | None) -> torch.Tensor:
        action = super().forward(obs_hist, goal)
        rows = torch.arange(1, obs_hist.shape[0] + 1, device=obs_hist.device)
        self._aux_loss = self.aux_weight * rows.to(action.dtype)
        return action

    def auxiliary_loss(self) -> torch.Tensor:
        self.forward_losses.append(self._aux_loss.detach())
        return self._aux_loss


class _StepRewardMdp(FakeMdp):
    """A state-dependent termination head keeps survival on the backward path."""

    def soft_termination(self, state, aux: dict[str, torch.Tensor]) -> torch.Tensor:
        del aux
        return torch.sigmoid(2 * state[0][..., 0])


def _learner_pair(
    tmp_path,
    *,
    device: str,
    policy_graph: bool,
    compile: bool,
    imag_checkpoint: bool = False,
) -> tuple[SuperMimicLearner, SuperMimicLearner]:
    config = eager_config(
        pi_batch=16,
        horizon=4,
        pi_opt="adam",
        policy_graph=policy_graph,
        compile=compile,
        imag_checkpoint=imag_checkpoint,
    )
    learners = []
    for name, per_step in (("batched", False), ("step", True)):
        env = FakeEnv()
        env.mdp = _StepRewardMdp()
        if per_step:
            env.mdp.reward_per_step = True
        torch.manual_seed(7)
        actor = _AuxiliaryActor()
        learner = make_learner(
            env,
            config,
            tmp_path / name,
            device=device,
            actor=actor,
        )
        torch.manual_seed(17)
        learner.collect(12)
        learners.append(learner)
    return learners[0], learners[1]


def _same_policy_update(learners: tuple[SuperMimicLearner, SuperMimicLearner]):
    results = []
    for learner in learners:
        torch.manual_seed(23)
        results.append(learner.policy_update())
    return results


def _assert_same_update(
    expected: SuperMimicLearner,
    actual: SuperMimicLearner,
    expected_metrics,
    actual_metrics,
) -> None:
    for reference, value in zip(expected_metrics, actual_metrics, strict=True):
        torch.testing.assert_close(value, reference, rtol=1e-5, atol=1e-6)
    for name in ("actor_module", "critic", "wm"):
        for reference, value in zip(
            getattr(expected, name).state_dict().values(),
            getattr(actual, name).state_dict().values(),
            strict=True,
        ):
            torch.testing.assert_close(value, reference, rtol=1e-5, atol=1e-6)
    for reference, value in zip(
        expected.actor_module.parameters(), actual.actor_module.parameters(), strict=True
    ):
        assert reference.grad is not None and value.grad is not None
        torch.testing.assert_close(value.grad, reference.grad, rtol=1e-5, atol=1e-6)
    for reference, value in zip(
        expected.actor.forward_losses, actual.actor.forward_losses, strict=True
    ):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


@pytest.mark.parametrize("imag_checkpoint", [False, True])
def test_step_reward_matches_batched_eager(tmp_path, imag_checkpoint: bool) -> None:
    batched, step = _learner_pair(
        tmp_path,
        device="cpu",
        policy_graph=False,
        compile=False,
        imag_checkpoint=imag_checkpoint,
    )
    assert batched._reward_per_step is False
    assert step._reward_per_step is True
    reward_batch_sizes = []
    for learner in (batched, step):
        reward_term = learner._reward_term_fn

        def record(*args, _reward_term=reward_term, _learner=learner):
            reward_batch_sizes.append((_learner._reward_per_step, args[1]["f"].shape[0]))
            return _reward_term(*args)

        learner._reward_term_fn = record

    expected, actual = _same_policy_update((batched, step))

    config = batched.config
    assert reward_batch_sizes == [
        (False, config.pi_batch * config.horizon),
        *[(True, config.pi_batch)] * config.horizon,
    ]
    _assert_same_update(batched, step, expected, actual)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("compile", [False, True])
def test_step_reward_matches_batched_policy_graph(tmp_path, compile: bool) -> None:
    batched, step = _learner_pair(
        tmp_path,
        device="cuda",
        policy_graph=True,
        compile=compile,
    )
    for update in range(7):
        expected, actual = _same_policy_update((batched, step))
        assert batched._pi_graph.replaying == (update >= 3)
        assert step._pi_graph.replaying == (update >= 3)
        _assert_same_update(batched, step, expected, actual)
