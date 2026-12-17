"""Generic actor auxiliary losses during imagination and their checkpoint/log contracts."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
import torch.nn as nn

from tests.fakes import FakeEnv, LinearActor, eager_config, make_config, make_learner, make_run
from unisupermimic import SuperMimicLearner


class AuxiliaryActor(LinearActor):
    """A per-row loss independent of the action network, making the objective easy to check."""

    def __init__(self) -> None:
        super().__init__()
        self.aux_weight = nn.Parameter(torch.tensor(0.2))
        self.forward_losses: list[torch.Tensor] = []
        self.stat_reads: list[torch.Tensor] = []

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor | None) -> torch.Tensor:
        action = super().forward(obs_hist, goal)
        rows = torch.arange(1, obs_hist.shape[0] + 1, device=obs_hist.device)
        self._aux_loss = self.aux_weight * rows.to(action.dtype)
        return action

    def auxiliary_loss(self) -> torch.Tensor:
        self.forward_losses.append(self._aux_loss.detach())
        return self._aux_loss

    def auxiliary_stats(self) -> dict[str, torch.Tensor]:
        self.stat_reads.append(self._aux_loss)
        return {"bc_loss": self._aux_loss}


class LatentActor(nn.Module):
    """Latent alignment whose target and policy action are outside the visual encoder graph."""

    def __init__(self) -> None:
        super().__init__()
        self.visual = nn.Linear(12, 4)
        self.anchor = nn.Linear(12, 4)
        self.action = nn.Linear(12, 2)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor | None) -> torch.Tensor:
        del goal
        observation = obs_hist.flatten(-2)
        latent = self.visual(observation)
        with torch.no_grad():
            target = self.anchor(observation)
        self._aux_loss = (latent - target).square().mean(-1)
        return self.action(observation)

    def auxiliary_loss(self) -> torch.Tensor:
        return self._aux_loss


def _same_collect(learners: tuple[SuperMimicLearner, ...], steps: int = 3) -> None:
    for learner in learners:
        torch.manual_seed(17)
        learner.collect(steps)


def _same_policy_update(
    learners: tuple[SuperMimicLearner, ...],
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    results = []
    for learner in learners:
        torch.manual_seed(23)
        results.append(learner.policy_update())
    return results


@pytest.mark.parametrize("imag_checkpoint", [False, True])
def test_per_row_losses_accumulate_over_imagination_horizon(
    tmp_path, imag_checkpoint: bool
) -> None:
    config = make_config(pi_opt="adam", imag_checkpoint=imag_checkpoint)
    plain_actor, auxiliary_actor = LinearActor(), AuxiliaryActor()
    auxiliary_actor.net.load_state_dict(plain_actor.net.state_dict())
    plain, auxiliary = (
        make_learner(FakeEnv(), config, tmp_path / name, actor=actor)
        for name, actor in (("plain", plain_actor), ("auxiliary", auxiliary_actor))
    )
    assert plain._actor_auxiliary_loss is None
    _same_collect((plain, auxiliary))

    plain_metrics, auxiliary_metrics = _same_policy_update((plain, auxiliary))

    assert len(auxiliary_actor.forward_losses) == config.horizon
    assert all(value.shape == (config.pi_batch,) for value in auxiliary_actor.forward_losses)
    expected = plain_metrics[0] + torch.stack(auxiliary_actor.forward_losses).sum(0).mean()
    torch.testing.assert_close(auxiliary_metrics[0], expected, rtol=0, atol=6e-8)
    # The independent auxiliary parameter does not change the imagined reward or critic target.
    torch.testing.assert_close(auxiliary_metrics[2], plain_metrics[2], rtol=0, atol=0)
    torch.testing.assert_close(auxiliary_metrics[1], plain_metrics[1], rtol=0, atol=0)


def test_latent_alignment_updates_only_the_visual_encoder(tmp_path) -> None:
    actor = LatentActor()
    learner = make_learner(FakeEnv(), make_config(pi_opt="adam"), tmp_path, actor=actor)
    learner.collect(3)
    anchor_before = [value.detach().clone() for value in actor.anchor.parameters()]
    visual_before = [value.detach().clone() for value in actor.visual.parameters()]

    learner.policy_update()

    assert all(value.grad is None for value in actor.anchor.parameters())
    assert all(
        value.grad is not None and torch.count_nonzero(value.grad)
        for value in actor.visual.parameters()
    )
    for before, after in zip(anchor_before, actor.anchor.parameters(), strict=True):
        torch.testing.assert_close(after, before, rtol=0, atol=0)
    assert any(
        not torch.equal(before, after)
        for before, after in zip(visual_before, actor.visual.parameters(), strict=True)
    )


class Recorder:
    def __init__(self) -> None:
        self.reports = []

    def start(self, run, **kwargs) -> None: ...

    def on_status(self, status) -> None: ...

    def on_warmup_done(self) -> None: ...

    def on_checkpoint(self, path) -> None: ...

    def finish(self) -> None: ...

    def close(self) -> None: ...

    def on_iteration(self, report) -> None:
        self.reports.append(report)


def test_auxiliary_stats_enter_iteration_and_period_metrics_as_detached_means(tmp_path) -> None:
    actor = AuxiliaryActor()
    learner = make_learner(FakeEnv(), make_config(pi_opt="adam"), tmp_path, actor=actor)
    recorder = Recorder()

    summary = learner.train(
        run=make_run(iterations=2, log_every=2, checkpoint_every=100), sink=recorder
    )

    expected = [float(value.detach().mean()) for value in actor.stat_reads]
    assert [report.metrics["bc_loss"] for report in recorder.reports] == pytest.approx(expected)
    assert recorder.reports[-1].period.metric_means["bc_loss"] == pytest.approx(
        sum(expected) / len(expected)
    )
    assert summary["bc_loss"] == pytest.approx(sum(expected) / len(expected))


def test_checkpoint_spec_distinguishes_the_auxiliary_hook(tmp_path) -> None:
    config = make_config(pi_opt="adam")
    learner = make_learner(FakeEnv(), config, tmp_path / "auxiliary", actor=AuxiliaryActor())
    state = learner.state_dict()
    hook = state["task"]["hooks"]["actor_auxiliary_loss"]
    assert (
        hook
        == f"{AuxiliaryActor.auxiliary_loss.__module__}.{AuxiliaryActor.auxiliary_loss.__qualname__}"
    )

    restored = make_learner(FakeEnv(), config, tmp_path / "restored", actor=AuxiliaryActor())
    restored.load_state_dict(state)
    plain = make_learner(FakeEnv(), config, tmp_path / "plain", actor=LinearActor())
    assert "actor_auxiliary_loss" not in plain.state_dict()["task"].get("hooks", {})
    with pytest.raises(ValueError, match="another task contract"):
        plain.load_state_dict(state)


def test_auxiliary_loss_requires_one_value_per_imagination_row(tmp_path) -> None:
    class ScalarLossActor(AuxiliaryActor):
        def auxiliary_loss(self) -> torch.Tensor:
            return self._aux_loss.mean()

    learner = make_learner(FakeEnv(), make_config(pi_opt="adam"), tmp_path, actor=ScalarLossActor())
    learner.collect(3)
    with pytest.raises(ValueError, match=r"shape \(pi_batch,\)"):
        learner.policy_update()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("compile", [False, True])
def test_auxiliary_policy_graph_matches_eager(tmp_path, compile: bool) -> None:
    config = eager_config(pi_opt="adam", compile=compile)
    plain_actor, graph_actor = AuxiliaryActor(), AuxiliaryActor()
    graph_actor.net.load_state_dict(plain_actor.net.state_dict())
    eager, graph = (
        make_learner(
            FakeEnv(),
            replace(config, policy_graph=policy_graph),
            tmp_path / name,
            device="cuda",
            actor=actor,
        )
        for name, policy_graph, actor in (
            ("eager", False, plain_actor),
            ("graph", True, graph_actor),
        )
    )
    _same_collect((eager, graph))

    for step in range(7):
        expected, actual = _same_policy_update((eager, graph))
        assert graph._pi_graph.replaying == (step >= 3)
        for reference, value in zip(expected, actual, strict=True):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
        for reference, value in zip(
            eager.actor_module.parameters(), graph.actor_module.parameters(), strict=True
        ):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
