"""Training-loop, checkpoint, EMA, exam and logging tests of the SuperMimic learner.

Everything here runs on the CPU; the CUDA-only behaviour is covered by the
cuda-graph, critic-graph and launch-overhead test modules.
"""

from __future__ import annotations

import copy
import csv
import warnings
from dataclasses import asdict, replace

import pytest
import torch
import torch.nn as nn
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from tests.fakes import (
    STATE_KEY,
    ExamFakeEnv,
    FakeEnv,
    FakeMdp,
    LinearActor,
    MarginFakeEnv,
    make_config,
    make_exam_config,
    make_run,
)
from unisupermimic import (
    CHECKPOINT_FORMAT,
    FloatingBaseCodec,
    JointTokenPolicy,
    MuonAdam,
    Policy,
    SuperMimicConfig,
    SuperMimicLearner,
    SuperMimicLogger,
)
from unisupermimic.training.logger import TRAIN_LOG_NAME

SEED = 0


def _quiet_logger(log_dir, **kwargs) -> SuperMimicLogger:
    """The reference sink without console output (TensorBoard optional)."""
    values = dict(env_name="FakeEnv", num_envs=2, log_dir=log_dir, console=False)
    values.update(kwargs)
    return SuperMimicLogger(**values)


def _assert_same_state(expected, actual) -> None:
    for name in ("wm", "actor_module", "critic"):
        original_state = getattr(expected, name).state_dict()
        restored_state = getattr(actual, name).state_dict()
        assert original_state.keys() == restored_state.keys()
        for key in original_state:
            torch.testing.assert_close(restored_state[key], original_state[key])


def test_constructor_writes_nothing_and_leaves_process_wide_torch_state_alone(tmp_path) -> None:
    matmul, cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = not matmul
    try:
        SuperMimicLearner(FakeEnv(), make_config(amp="none"), tmp_path / "fp32")
        SuperMimicLearner(FakeEnv(), make_config(amp="bf16"), tmp_path / "bf16")
        # TF32, seeding and inductor settings belong to the application.
        assert torch.backends.cuda.matmul.allow_tf32 is (not matmul)
        assert torch.backends.cudnn.allow_tf32 is cudnn
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn
    assert not (tmp_path / "fp32").exists()
    assert not (tmp_path / "bf16").exists()


def test_seed_seeds_the_global_generators_before_the_networks_are_built(tmp_path) -> None:
    torch.manual_seed(99)
    unseeded = SuperMimicLearner(FakeEnv(), make_config(), tmp_path / "unseeded")
    torch.manual_seed(99)
    reference = SuperMimicLearner(FakeEnv(), make_config(), tmp_path / "reference")
    _assert_same_state(reference, unseeded)  # without a seed the learner does not reseed

    torch.manual_seed(5)
    seeded = SuperMimicLearner(FakeEnv(), make_config(), tmp_path / "seeded", seed=7)
    torch.manual_seed(7)
    expected = SuperMimicLearner(FakeEnv(), make_config(), tmp_path / "expected")
    _assert_same_state(expected, seeded)


def test_actor_factory_and_model_spec_checkpoint_roundtrip(tmp_path) -> None:
    config = make_config()
    model_spec = {"policy": {"name": "custom", "version": 1, "config": {"width": 8, "heads": 2}}}
    calls = []

    def factory(mdp, received_config):
        calls.append((mdp, received_config))
        return Policy(
            mdp.obs_dim,
            mdp.goal_dim,
            mdp.codec.action_dim,
            hist=mdp.history_length,
            z_dim=config.z_dim,
            hidden=config.policy_hidden,
        )

    learner = SuperMimicLearner(
        FakeEnv(),
        config,
        tmp_path,
        actor_factory=factory,
        model_spec=model_spec,
        seed=SEED,
    )
    assert calls == [(learner.mdp, config)]
    model_spec["policy"]["name"] = "changed after construction"
    assert learner.model_spec["policy"]["name"] == "custom"

    learner.train(run=make_run())
    checkpoint = torch.load(tmp_path / "last.pt", weights_only=True)
    assert checkpoint["model_spec"] == learner.model_spec
    assert "model_spec" not in checkpoint["task"]
    assert "rng_state" in checkpoint
    expected_random = torch.rand(4)

    resumed = SuperMimicLearner(
        FakeEnv(), config, tmp_path / "resumed", actor_factory=factory, seed=123
    )
    resumed.load(tmp_path / "last.pt")

    assert resumed.model_spec == learner.model_spec
    _assert_same_state(learner, resumed)
    assert isinstance(learner.opt_pi, MuonAdam) and isinstance(resumed.opt_pi, MuonAdam)
    for original, restored in zip(learner.opt_pi.momentum, resumed.opt_pi.momentum, strict=True):
        torch.testing.assert_close(restored, original)
    torch.testing.assert_close(torch.rand(4), expected_random)


def test_actor_factory_validates_its_input_and_output(tmp_path) -> None:
    with pytest.raises(ValueError, match="either actor or actor_factory"):
        SuperMimicLearner(
            FakeEnv(),
            make_config(pi_opt="adam"),
            tmp_path / "both",
            actor=LinearActor(),
            actor_factory=lambda mdp, config: LinearActor(),
        )
    with pytest.raises(TypeError, match="does not provide the SuperMimic actor contract"):
        SuperMimicLearner(
            FakeEnv(),
            make_config(),
            tmp_path / "invalid",
            actor_factory=lambda mdp, config: object(),
        )
    with pytest.raises(TypeError):
        SuperMimicLearner(
            FakeEnv(), make_config(), tmp_path / "json", model_spec={"policy": object()}
        )


def test_custom_actor_declares_exact_muon_parameters(tmp_path) -> None:
    config = make_config()
    actor = Policy(6, 6, 2, hist=2, z_dim=config.z_dim, hidden=config.policy_hidden)
    selected = actor.enc[2].weight
    actor.muon_parameters = lambda: (selected,)

    learner = SuperMimicLearner(FakeEnv(), config, tmp_path, actor=actor)

    assert isinstance(learner.opt_pi, MuonAdam)
    assert learner.opt_pi.muon_parameters == [selected]
    adam_parameters = {
        id(parameter) for group in learner.opt_pi.adam.param_groups for parameter in group["params"]
    }
    assert id(selected) not in adam_parameters


def test_env_records_are_validated_against_the_contract(tmp_path) -> None:
    class Broken(FakeEnv):
        def step(self, actions):
            state = super().step(actions)
            del state.info["supermimic"]["f"]
            return state

    class NoMdp(FakeEnv):
        @property
        def supermimic_mdp(self):
            raise AttributeError("no mdp")

    learner = SuperMimicLearner(Broken(), make_config(), tmp_path)
    with pytest.raises(ValueError, match="missing \\['f'\\]"):
        learner.collect(1)
    with pytest.raises(TypeError, match="does not provide the SuperMimic MDP contract"):
        SuperMimicLearner(NoMdp(), make_config(), tmp_path)
    with pytest.raises(TypeError, match="does not provide the SuperMimic actor contract"):
        SuperMimicLearner(FakeEnv(), make_config(), tmp_path, actor=object())
    # A task's own actor is any module with the actor's forward; the default Muon
    # optimizer needs hidden Linear layers, so a tiny one goes with Adam.
    with pytest.raises(ValueError, match="MuonAdam requires at least one hidden Linear"):
        SuperMimicLearner(FakeEnv(), make_config(), tmp_path, actor=LinearActor())
    linear = SuperMimicLearner(
        FakeEnv(), make_config(pi_opt="adam"), tmp_path / "linear", actor=LinearActor()
    )
    assert not hasattr(linear.actor, "update_normalizers")
    linear.collect(2)


@pytest.mark.parametrize("imag_checkpoint", [False, True])
def test_policy_objective_accumulates_actor_auxiliary_loss_over_horizon(
    tmp_path, imag_checkpoint
) -> None:
    class AuxiliaryActor(LinearActor):
        def __init__(self, value: float) -> None:
            super().__init__()
            self.value = value
            self._auxiliary = torch.zeros(0)

        def forward(self, obs_hist, goal):
            output = super().forward(obs_hist, goal)
            self._auxiliary = output.new_full((output.shape[0],), self.value)
            return output

        def auxiliary_loss(self):
            return self._auxiliary

        def auxiliary_stats(self):
            return {"actor_bc": self._auxiliary.mean().detach()}

    config = make_config(pi_opt="adam", no_critic=True, imag_checkpoint=imag_checkpoint)
    actor = LinearActor()
    auxiliary_actor = AuxiliaryActor(0.25)
    auxiliary_actor.load_state_dict(actor.state_dict())
    baseline = SuperMimicLearner(FakeEnv(), config, tmp_path / "baseline", actor=actor, seed=SEED)
    with_auxiliary = SuperMimicLearner(
        FakeEnv(), config, tmp_path / "auxiliary", actor=auxiliary_actor, seed=SEED
    )
    baseline.collect(3)
    with_auxiliary.collect(3)
    start, history = baseline._sample_valid_starts(config.pi_batch)

    def policy_loss(learner):
        context = start.get("xi")
        normalized_context = None if context is None else learner.mdp.normalize_context(context)
        return learner._pi_loss_grads(
            start,
            history,
            normalized_context,
            learner._v_mean,
            learner._v_std,
            set_to_none=True,
            capturable=False,
        )[0].detach()

    baseline_loss = policy_loss(baseline)
    auxiliary_loss = policy_loss(with_auxiliary)
    torch.testing.assert_close(
        auxiliary_loss - baseline_loss,
        torch.tensor(config.horizon * auxiliary_actor.value),
    )
    torch.testing.assert_close(
        with_auxiliary._actor_extra_metrics()["actor_bc"], torch.tensor(0.25)
    )


def test_collect_and_updates_run_on_cpu(tmp_path) -> None:
    learner = SuperMimicLearner(FakeEnv(), make_config(), tmp_path)

    optimizers = (learner.opt_wm, learner.opt_pi, learner.opt_v)
    assert all(optimizer.defaults["fused"] is False for optimizer in optimizers)

    learner.collect(3)
    wm_loss, wm_error = learner.wm_update()
    policy_loss, value_loss, imagined_reward, grad_norm, survival = learner.policy_update()

    assert learner.buffer.size == 3
    assert learner.sim_steps == 6
    assert learner.obs_hist.shape == (2, 2, 6)
    for metric in (
        wm_loss,
        wm_error,
        policy_loss,
        value_loss,
        imagined_reward,
        grad_norm,
        survival,
    ):
        assert metric.ndim == 0
        assert torch.isfinite(metric)
    assert learner._v_init
    assert learner._v_std >= 0.01
    # The default actor is the goal-conditioned policy built from the MDP's dimensions.
    assert isinstance(learner.actor_module, nn.Module)
    assert learner.actor_module.enc[0].in_features == 6  # goal_dim of the fake task
    assert learner.actor_module.dec[-1].out_features == 2


def test_structured_codec_targets_feed_the_increment_normalizer(tmp_path) -> None:
    env = FakeEnv()
    env.mdp.codec = FloatingBaseCodec(2, structured=True)
    learner = SuperMimicLearner(env, make_config(), tmp_path)

    assert learner.wm.codec.structured is True

    learner.collect(3)
    _, _ = learner.wm_update()

    assert learner.wm.out_norm.count > 0
    assert learner.wm.inc_norm.count == learner.wm.out_norm.count


def test_invalid_settings_are_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="pi_opt must be one of"):
        make_config(pi_opt="sgd")
    with pytest.raises(ValueError, match="wm_opt must be one of"):
        make_config(wm_opt="sgd")
    with pytest.raises(ValueError, match="critic_update must be one of"):
        make_config(critic_update="compiled")
    with pytest.raises(ValueError, match="exam_frac must be in"):
        make_config(exam_frac=2.0, pi_ema=0.9)


def test_muon_updates_hidden_matrices_and_runs_on_cpu(tmp_path) -> None:
    cfg = make_config(pi_opt="muon", wm_opt="muon")
    learner = SuperMimicLearner(FakeEnv(), cfg, tmp_path)

    assert isinstance(learner.opt_wm, MuonAdam)
    assert isinstance(learner.opt_pi, MuonAdam)
    assert not isinstance(learner.opt_v, MuonAdam)

    world_model_muon = {id(parameter) for parameter in learner.opt_wm.muon_parameters}
    policy_muon = {id(parameter) for parameter in learner.opt_pi.muon_parameters}
    world_model_hidden = learner.wm.net[3]
    policy_encoder_hidden = learner.actor_module.enc[2]
    policy_decoder_hidden = learner.actor_module.dec[2]
    assert isinstance(world_model_hidden, torch.nn.Linear)
    assert isinstance(policy_encoder_hidden, torch.nn.Linear)
    assert isinstance(policy_decoder_hidden, torch.nn.Linear)
    assert id(world_model_hidden.weight) in world_model_muon
    assert id(policy_encoder_hidden.weight) in policy_muon
    assert id(policy_decoder_hidden.weight) in policy_muon
    assert id(learner.wm.net[0].weight) not in world_model_muon
    assert id(learner.wm.net[-1].weight) not in world_model_muon
    assert id(learner.actor_module.enc[0].weight) not in policy_muon
    assert id(learner.actor_module.dec[-1].weight) not in policy_muon

    learner.collect(3)
    wm_loss, wm_error = learner.wm_update()
    policy_loss, value_loss, imagined_reward, grad_norm, survival = learner.policy_update()
    for metric in (
        wm_loss,
        wm_error,
        policy_loss,
        value_loss,
        imagined_reward,
        grad_norm,
        survival,
    ):
        assert metric.ndim == 0
        assert torch.isfinite(metric)


def test_muon_optimizer_checkpoint_roundtrip(tmp_path) -> None:
    cfg = make_config(pi_opt="muon", wm_opt="muon")
    learner = SuperMimicLearner(FakeEnv(), cfg, tmp_path)
    learner.collect(3)
    learner.wm_update()
    learner.policy_update()
    learner.save()

    resumed = SuperMimicLearner(FakeEnv(), cfg, tmp_path / "resumed")
    resumed.load(tmp_path / "last.pt")

    assert isinstance(resumed.opt_wm, MuonAdam)
    assert isinstance(resumed.opt_pi, MuonAdam)
    assert len(resumed.opt_wm.momentum) == len(learner.opt_wm.momentum)
    assert len(resumed.opt_pi.momentum) == len(learner.opt_pi.momentum)
    for name, value in learner.wm.named_parameters():
        torch.testing.assert_close(resumed.wm.state_dict()[name], value)
    for name, value in learner.actor_module.state_dict().items():
        if name in dict(learner.actor_module.named_parameters()):
            torch.testing.assert_close(resumed.actor_module.state_dict()[name], value)
    for original, restored in zip(learner.opt_wm.momentum, resumed.opt_wm.momentum, strict=True):
        torch.testing.assert_close(restored, original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_muon_updates_run_with_fused_adam_on_cuda(tmp_path) -> None:
    cfg = make_config(pi_opt="muon", wm_opt="muon")
    learner = SuperMimicLearner(FakeEnv(), cfg, tmp_path, device="cuda")

    assert learner.opt_wm.adam.defaults["fused"] is True
    assert learner.opt_pi.adam.defaults["fused"] is True
    learner.collect(3)
    wm_loss, _ = learner.wm_update()
    policy_loss, value_loss, _, _, _ = learner.policy_update()

    assert torch.isfinite(wm_loss)
    assert torch.isfinite(policy_loss)
    assert torch.isfinite(value_loss)


def test_no_sync_and_host_sampling_return_full_batch(tmp_path) -> None:
    cfg = make_config()
    for no_sync in (False, True):
        learner = SuperMimicLearner(
            FakeEnv(), replace(cfg, no_sync=no_sync), tmp_path / f"no_sync_{no_sync}"
        )
        learner.collect(4)
        starts, histories = learner._sample_valid_starts(cfg.pi_batch)
        for value in list(starts.values()) + list(histories.values()):
            assert value.shape[0] == cfg.pi_batch


def test_pi_ema_disabled_by_default(tmp_path) -> None:
    learner = SuperMimicLearner(FakeEnv(), make_config(), tmp_path)
    assert learner.pi_avg is None


def test_ema_policy_averages_weights(tmp_path) -> None:
    decay = 0.995
    learner = SuperMimicLearner(FakeEnv(), replace(make_config(), pi_ema=decay), tmp_path)
    learner.collect(3)
    learner.policy_update()  # first call initializes the average to the live weights
    previous = {
        name: parameter.detach().clone()
        for name, parameter in learner.actor_module.named_parameters()
    }

    learner.policy_update()

    for name, parameter in learner.actor_module.named_parameters():
        expected = decay * previous[name] + (1 - decay) * parameter.detach()
        torch.testing.assert_close(learner.pi_avg.module.state_dict()[name], expected)


def test_ema_update_matches_torch_averaged_model_without_host_reads(tmp_path) -> None:
    decay = 0.995
    device = "cuda" if torch.cuda.is_available() else "cpu"
    learner = SuperMimicLearner(
        FakeEnv(), replace(make_config(), pi_ema=decay), tmp_path, device=device
    )
    # The torch implementation this replaces, driven on the same live policy.
    reference = AveragedModel(
        learner.actor_module, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=True
    )
    for _ in range(3):
        learner.collect(2)
        learner.policy_update()
        reference.update_parameters(learner.actor_module)

    actual = learner.pi_avg.module.state_dict()
    expected = reference.module.state_dict()
    assert actual.keys() == expected.keys()
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
    assert learner.pi_avg.n_averaged.item() == reference.n_averaged.item() == 3

    if device == "cuda":
        # torch's version reads its device-side counter on the host twice per call; the
        # replacement issues its kernels without a synchronizing operation.
        torch.cuda.synchronize()
        with warnings.catch_warnings():
            # The mode is a prototype; its warning is not what this test is about.
            warnings.simplefilter("ignore", UserWarning)
            torch.cuda.set_sync_debug_mode(2)  # any synchronizing CUDA operation raises
            try:
                learner._update_ema()
                with pytest.raises(RuntimeError, match="synchronizing"):
                    reference.update_parameters(learner.actor_module)
            finally:
                torch.cuda.set_sync_debug_mode(0)


def test_ema_policy_checkpoint_and_resume(tmp_path) -> None:
    cfg = replace(make_config(), pi_ema=0.995)
    learner = SuperMimicLearner(FakeEnv(), cfg, tmp_path)
    learner.collect(3)
    learner.policy_update()

    learner.save()
    checkpoint = torch.load(tmp_path / "last.pt", weights_only=True)
    assert set(checkpoint["models"]) == {"world_model", "policy", "policy_live", "critic"}
    live = learner.actor_module.state_dict()
    averaged = learner.pi_avg.module.state_dict()
    for name, value in live.items():
        torch.testing.assert_close(checkpoint["models"]["policy_live"][name], value)
    for name, value in averaged.items():
        torch.testing.assert_close(checkpoint["models"]["policy"][name], value)

    resumed = SuperMimicLearner(FakeEnv(), cfg, tmp_path / "resumed")
    resumed.load(tmp_path / "last.pt")
    for name, value in live.items():
        torch.testing.assert_close(resumed.actor_module.state_dict()[name], value)
    for name, value in averaged.items():
        torch.testing.assert_close(resumed.pi_avg.module.state_dict()[name], value)
    torch.testing.assert_close(resumed.pi_avg.n_averaged, learner.pi_avg.n_averaged, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_collect_and_updates_run_with_fused_adam_on_cuda(tmp_path) -> None:
    learner = SuperMimicLearner(FakeEnv(), make_config(), tmp_path, device="cuda")

    assert learner.device.type == "cuda"
    optimizers = (learner.opt_wm, learner.opt_pi, learner.opt_v)
    assert all(optimizer.defaults["fused"] is True for optimizer in optimizers)

    learner.collect(3)
    wm_loss, _ = learner.wm_update()
    policy_loss, value_loss, _, _, _ = learner.policy_update()

    assert torch.isfinite(wm_loss)
    assert torch.isfinite(policy_loss)
    assert torch.isfinite(value_loss)


def test_matching_explicit_device_disables_bridging(tmp_path) -> None:
    env = FakeEnv()
    learner = SuperMimicLearner(env, make_config(), tmp_path, device="cpu")

    assert learner._bridged is False
    assert learner.mdp is env.mdp


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_bridged_learner_moves_training_to_mps(tmp_path) -> None:
    env = FakeEnv()
    learner = SuperMimicLearner(env, make_config(), tmp_path, device="mps")

    assert learner._bridged is True
    assert learner.device == torch.device("mps")
    assert learner.mdp.moved_to == torch.device("mps")

    learner.collect(3)
    wm_loss, _ = learner.wm_update()
    policy_loss, value_loss, imagined_reward, grad_norm, survival = learner.policy_update()

    assert learner.buffer.data["s"].device.type == "mps"
    assert learner.obs_hist.device.type == "mps"
    for metric in (wm_loss, policy_loss, value_loss, imagined_reward, grad_norm, survival):
        assert metric.ndim == 0
        assert torch.isfinite(metric)
    # The env stays on its own device across the bridge.
    assert env.state is not None
    current = env.state.info[STATE_KEY]
    assert current["s"].device.type == "cpu"


def test_checkpoint_roundtrip_and_resume(tmp_path) -> None:
    cfg = make_config()
    learner = SuperMimicLearner(FakeEnv(), cfg, tmp_path, seed=SEED)
    final = learner.train(run=make_run())

    assert final["completed"] is True
    assert final["iteration"] == 1
    checkpoint_path = tmp_path / "last.pt"
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    assert set(checkpoint) == {
        "format",
        "algorithm",
        "config",
        "task",
        "iteration",
        "wall_time",
        "sim_steps",
        "models",
        "value_scale",
        "ema_updates",
        "optimizers",
        "rng_state",
        "saved_at",
    }
    assert checkpoint["format"] == CHECKPOINT_FORMAT and checkpoint["algorithm"] == "supermimic"
    assert set(checkpoint["optimizers"]) == {"world_model", "policy", "critic"}
    small = torch.load(tmp_path / "ckpt_000001.pt", weights_only=True)
    assert "optimizers" not in small
    assert set(small) == set(checkpoint) - {"optimizers", "rng_state"}
    # The core writes checkpoints and nothing else: no log file, no run metadata.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["ckpt_000001.pt", "last.pt"]

    resumed = SuperMimicLearner(FakeEnv(), cfg, tmp_path / "resumed")
    with pytest.raises(ValueError, match="needs a checkpoint saved with its optimizer state"):
        resumed.load(tmp_path / "ckpt_000001.pt")
    with pytest.raises(ValueError, match="not a SuperMimic checkpoint of format"):
        resumed.load_state_dict({"pi": {}})
    foreign = copy.deepcopy(checkpoint)
    foreign["task"]["goal_dim"] += 1
    with pytest.raises(ValueError, match="another task contract"):
        resumed.load_state_dict(foreign)
    resumed.load(checkpoint_path)
    assert resumed.iteration == learner.iteration
    assert resumed.sim_steps == learner.sim_steps
    assert resumed.wall_time == checkpoint["wall_time"]
    _assert_same_state(learner, resumed)
    torch.testing.assert_close(resumed._v_mean, learner._v_mean, rtol=0, atol=0)
    torch.testing.assert_close(resumed._v_std, learner._v_std, rtol=0, atol=0)

    resumed_final = resumed.train(run=make_run(iterations=2))
    assert resumed_final["completed"] is True
    assert resumed_final["iteration"] == 2
    assert resumed_final["sim_steps"] > final["sim_steps"]


def test_resume_rebuilds_required_buffer_history(tmp_path) -> None:
    cfg = make_config()
    learner = SuperMimicLearner(FakeEnv(), cfg, tmp_path)
    learner.train(run=make_run())
    resumed = SuperMimicLearner(FakeEnv(), replace(cfg, wm_window=6), tmp_path / "resumed")

    resumed.train(resume=tmp_path / "last.pt", run=make_run())

    assert resumed.buffer.size >= 6


def test_tensorboard_backend_logs_real_metric_names(tmp_path) -> None:
    learner = SuperMimicLearner(FakeEnv(), make_config(), tmp_path)
    learner.train(run=make_run(), sink=_quiet_logger(tmp_path, tensorboard=True))

    event_files = list(tmp_path.glob("events.out.tfevents.*"))
    assert len(event_files) == 1
    accumulator = EventAccumulator(str(tmp_path))
    accumulator.Reload()
    tags = set(accumulator.Tags()["scalars"])
    expected = {
        "Loss/world_model",
        "Loss/world_model_err8",
        "Loss/policy",
        "Loss/value",
        "Loss/imagined_reward",
        "Loss/imagined_survival",
        "Train/grad_norm",
        "Train/learning_rate",
        "Reward/sim_step_norm",
        "Episode/length",
        "Episode/return_norm",
        "Episode/terminated_frac",
        "Perf/iteration_time",
        "Perf/collect_time",
        "Perf/learning_time",
        "Perf/it_per_s",
        "Perf/sim_steps_per_s",
    }
    assert expected <= tags


def test_tensorboard_logs_actor_auxiliary_metrics(tmp_path) -> None:
    class AuxiliaryActor(LinearActor):
        def __init__(self) -> None:
            super().__init__()
            self._auxiliary = torch.zeros(0)

        def forward(self, obs_hist, goal):
            output = super().forward(obs_hist, goal)
            self._auxiliary = output.new_full((output.shape[0],), 0.25)
            return output

        def auxiliary_loss(self):
            return self._auxiliary

        def auxiliary_stats(self):
            return {"actor_bc": self._auxiliary.mean().detach()}

    learner = SuperMimicLearner(
        FakeEnv(), make_config(pi_opt="adam"), tmp_path, actor=AuxiliaryActor()
    )
    learner.train(run=make_run(), sink=_quiet_logger(tmp_path, tensorboard=True))

    accumulator = EventAccumulator(str(tmp_path))
    accumulator.Reload()
    assert "Auxiliary/actor_bc" in set(accumulator.Tags()["scalars"])


def test_the_default_sink_writes_nothing(tmp_path) -> None:
    learner = SuperMimicLearner(FakeEnv(), make_config(), tmp_path)
    learner.train(run=make_run(iterations=2, checkpoint_every=100))

    # Only the checkpoints remain (the last iteration always writes one): no log, no events.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["ckpt_000002.pt", "last.pt"]


def test_console_logger_writes_train_log_csv(tmp_path) -> None:
    learner = SuperMimicLearner(FakeEnv(), make_config(), tmp_path)
    summary = learner.train(run=make_run(), sink=_quiet_logger(tmp_path, tensorboard=False))

    with (tmp_path / TRAIN_LOG_NAME).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    assert len(rows) == 2
    assert rows[0][:3] == ["iteration", "wall_h", "sim_steps"]
    assert rows[1][0] == "1"
    # The summary is the last log row (the CSV rounds to six significant digits).
    assert summary["wm_loss"] == pytest.approx(float(rows[1][rows[0].index("wm_loss")]), rel=1e-5)
    assert summary["it_per_s"] == pytest.approx(float(rows[1][rows[0].index("it_per_s")]), rel=1e-5)
    assert list(tmp_path.glob("events.out.tfevents.*")) == []


def test_nonfinite_actor_metric_aborts_before_checkpoint(tmp_path) -> None:
    learner = SuperMimicLearner(FakeEnv(), make_config(), tmp_path)
    learner.policy_update = lambda: (
        torch.tensor(float("nan")),
        torch.zeros(()),
        torch.zeros(()),
        torch.zeros(()),
        torch.ones(()),
    )
    with pytest.raises(FloatingPointError, match="non-finite pi_loss"):
        learner.train(run=make_run())
    assert not (tmp_path / "last.pt").exists()


def test_nonfinite_world_model_metric_aborts_before_checkpoint(tmp_path) -> None:
    learner = SuperMimicLearner(FakeEnv(), make_config(), tmp_path)
    learner.wm_update = lambda: (torch.tensor(float("nan")), torch.zeros(()))
    with pytest.raises(FloatingPointError, match="non-finite wm_loss"):
        learner.train(run=make_run())
    assert not (tmp_path / "last.pt").exists()


def test_early_nonfinite_world_model_batch_cannot_be_masked_by_later_batches(tmp_path) -> None:
    learner = SuperMimicLearner(FakeEnv(), make_config(wm_batches=2), tmp_path)
    calls = 0

    def wm_update() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal calls
        calls += 1
        return torch.tensor(float("nan") if calls == 1 else 0.0), torch.zeros(())

    learner.wm_update = wm_update
    # The verdicts stay on the device until ``train`` reads them (right away here: the only
    # iteration writes a checkpoint), so the remaining batches of the iteration do run; the
    # AND keeps the first one's.
    with pytest.raises(FloatingPointError, match="non-finite wm_loss"):
        learner.train(run=make_run())
    assert calls == 2
    assert not (tmp_path / "ckpt_000001.pt").exists()
    assert not (tmp_path / "last.pt").exists()


def test_nonfinite_world_model_error_is_reported_after_the_policy_update(tmp_path) -> None:
    learner = SuperMimicLearner(FakeEnv(), make_config(), tmp_path)
    learner.wm_update = lambda: (torch.zeros(()), torch.tensor(float("inf")))
    updates = 0
    policy_update = learner.policy_update

    def counting_update():
        nonlocal updates
        updates += 1
        return policy_update()

    learner.policy_update = counting_update
    with pytest.raises(FloatingPointError, match="non-finite wm_err8"):
        learner.train(run=make_run())
    assert updates == 1
    assert not (tmp_path / "last.pt").exists()


def test_iteration_metrics_are_read_after_the_next_train_phase_is_issued(tmp_path) -> None:
    """The verdict of iteration k is read once iteration k+1's collect and train phase are queued.

    That keeps the GPU busy while the host waits, and busy through the next collect, which is
    issued next. The cost: the update of iteration k+1 is issued before iteration k's verdict
    is known. It must not go further than that: the read happens before iteration k+2 issues
    anything, and nothing is checkpointed for a diverged model.
    """

    learner = SuperMimicLearner(FakeEnv(), make_config(), tmp_path)
    events: list[str] = []
    collect, policy_update = learner.collect, learner.policy_update
    updates = 0

    def collecting(steps: int) -> None:
        collect(steps)
        events.append("collect")

    def updating() -> tuple[torch.Tensor, ...]:
        nonlocal updates
        updates += 1
        events.append("update")
        metrics = policy_update()
        if updates == 3:
            return (torch.tensor(float("nan")), *metrics[1:])
        return metrics

    learner.collect, learner.policy_update = collecting, updating
    with pytest.raises(FloatingPointError, match="non-finite pi_loss at iteration 3"):
        learner.train(run=make_run(iterations=6, checkpoint_every=100))

    # The third iteration's verdict was read after the fourth iteration's collect and train
    # phase had been issued, and before the fifth iteration's collect.
    assert updates == 4
    assert events[-3:] == ["update", "collect", "update"]
    assert events.count("collect") == 5  # the buffer warm-up and four iterations
    assert not (tmp_path / "last.pt").exists()


def test_deferred_iteration_reads_log_the_same_rows_as_immediate_ones(tmp_path) -> None:
    def table(name: str, ckpt_every: int) -> list[list[str]]:
        config = replace(make_config(), pi_ema=0.995)
        SuperMimicLearner(FakeEnv(), config, tmp_path / name, seed=SEED).train(
            run=make_run(iterations=6, log_every=2, checkpoint_every=ckpt_every),
            sink=_quiet_logger(tmp_path / name),
        )
        with (tmp_path / name / TRAIN_LOG_NAME).open(encoding="utf-8", newline="") as stream:
            return list(csv.reader(stream))

    # A checkpoint iteration reads its metrics right away, so with a checkpoint every
    # iteration nothing is deferred: the deferred log must match it column for column.
    deferred, immediate = table("deferred", 100), table("immediate", 1)
    assert deferred[0] == immediate[0]
    assert [row[0] for row in deferred[1:]] == [row[0] for row in immediate[1:]] == ["2", "4", "6"]
    volatile = [deferred[0].index("wall_h"), deferred[0].index("it_per_s")]
    for deferred_row, immediate_row in zip(deferred[1:], immediate[1:], strict=True):
        assert [c for i, c in enumerate(deferred_row) if i not in volatile] == [
            c for i, c in enumerate(immediate_row) if i not in volatile
        ]


def test_exam_default_config_keeps_exams_fully_off(tmp_path) -> None:
    env = FakeEnv()
    learner = SuperMimicLearner(env, make_config(), tmp_path)

    assert learner._exam_rows_planned == 0
    assert learner._exam_rows == 0
    assert learner._exam_share == 0.0
    learner._advance_exam_schedule(10**6)
    assert learner._exam_rows == 0  # a plain env without the hook is never touched

    learner.collect(3)
    learner.wm_update()
    learner.policy_update()
    starts, histories = learner._sample_valid_starts(4)
    for value in list(starts.values()) + list(histories.values()):
        assert value.shape[0] == 4
    assert learner.stats["exam_surv"] == []


def test_exam_config_requires_ema_policy_and_exam_capable_env(tmp_path) -> None:
    with pytest.raises(ValueError, match="pi_ema > 0"):
        make_exam_config(pi_ema=0.0)
    with pytest.raises(TypeError, match="enable_supermimic_exams"):
        SuperMimicLearner(FakeEnv(), make_exam_config(), tmp_path)
    with pytest.raises(ValueError, match="exam_frac must be in"):
        make_exam_config(exam_frac=2.0)
    with pytest.raises(TypeError, match="enable_supermimic_exams"):
        SuperMimicLearner(FakeEnv(), replace(make_config(), exam_frac=0.9, pi_ema=0.995), tmp_path)


def test_exam_schedule_activates_once_and_ramps_imagination_share(tmp_path) -> None:
    env = ExamFakeEnv()
    learner = SuperMimicLearner(env, make_exam_config(), tmp_path)

    learner._advance_exam_schedule(0)
    assert env.exam_activations == []
    learner._advance_exam_schedule(1)
    assert env.exam_activations == [4]  # exam_frac 0.5 of 8 envs, assigned once
    assert learner._exam_rows == 4
    assert learner._exam_share == pytest.approx(0.5)
    learner._advance_exam_schedule(3)
    assert env.exam_activations == [4]
    assert learner._exam_share == pytest.approx(0.5 + 0.5 * (0.9 - 0.5))
    learner._advance_exam_schedule(100)
    assert learner._exam_share == pytest.approx(0.9)


def test_exam_rows_act_with_the_ema_policy_and_record_survival(tmp_path) -> None:
    learner = SuperMimicLearner(ExamFakeEnv(), make_exam_config(), tmp_path)
    learner._advance_exam_schedule(1)
    joints = learner.mdp.codec.action_dim

    def constant_policy(obs_hist: torch.Tensor, goal: torch.Tensor | None) -> torch.Tensor:
        del goal
        return torch.full((obs_hist.shape[0], joints), 5.0)

    learner.pi_avg.module.forward = constant_policy
    learner.collect(1)

    row = (learner.buffer.ptr - 1) % learner.buffer.steps
    actions = learner.buffer.data["a"][row]
    torch.testing.assert_close(actions[-4:], torch.full((4, joints), 5.0))
    # Practice rows keep the live policy (not the constant EMA output).
    assert not torch.allclose(actions[:-4], torch.full_like(actions[:-4], 5.0))
    # FakeMdp reports zero danger, so every exam row survives.
    assert len(learner.stats["exam_surv"]) == 1
    assert learner.stats["exam_surv"][0] == pytest.approx(1.0)


def test_exam_done_statistics_count_practice_rows_only(tmp_path) -> None:
    learner = SuperMimicLearner(ExamFakeEnv(), make_exam_config(), tmp_path)
    learner._advance_exam_schedule(1)

    learner.collect(4)  # FakeEnv episodes end at episode step 3

    # All 8 rows of the fake env finish together on the third step; only the
    # 4 practice rows enter the done statistic (the fake env reports ``term`` on
    # every step, so the per-step done counts of all four steps are logged).
    assert [float(value) for value in learner.stats["done"]] == pytest.approx([0.0, 0.0, 4.0, 0.0])


def test_exam_starts_flow_into_valid_start_sampling(tmp_path) -> None:
    learner = SuperMimicLearner(ExamFakeEnv(), make_exam_config(), tmp_path)
    learner.collect(3)
    learner._advance_exam_schedule(1)
    calls: list[tuple[int, float]] = []
    original = learner.buffer.sample_starts

    def spy(batch: int, hist: int, exam_rows: int = 0, exam_prob: float = 0.0):
        calls.append((exam_rows, exam_prob))
        return original(batch, hist, exam_rows=exam_rows, exam_prob=exam_prob)

    learner.buffer.sample_starts = spy
    starts, histories = learner._sample_valid_starts(4)

    assert starts["s"].shape[0] == 4
    assert histories["s"].shape[0] == 4
    assert calls == [(4, pytest.approx(0.5))]


def test_exam_survival_is_logged_to_tensorboard(tmp_path) -> None:
    learner = SuperMimicLearner(ExamFakeEnv(), make_exam_config(), tmp_path)
    learner.train(run=make_run(iterations=3), sink=_quiet_logger(tmp_path, tensorboard=True))

    event_files = list(tmp_path.glob("events.out.tfevents.*"))
    assert len(event_files) == 1
    accumulator = EventAccumulator(str(tmp_path))
    accumulator.Reload()
    tags = set(accumulator.Tags()["scalars"])
    assert "Exam/survival" in tags
    events = accumulator.Scalars("Exam/survival")
    # Iteration 0 runs without exams; iterations 1 and 2 log survival.
    assert [event.step for event in events] == [2, 3]


def test_margin_mode_requires_exams_and_a_margin_capable_env(tmp_path) -> None:
    with pytest.raises(ValueError, match="exam_margin requires exam_frac"):
        SuperMimicLearner(
            MarginFakeEnv(), make_exam_config(exam_frac=0.0, exam_margin=True), tmp_path
        )
    with pytest.raises(TypeError, match="configure_supermimic_exam_margin"):
        SuperMimicLearner(ExamFakeEnv(), make_exam_config(exam_margin=True), tmp_path)
    with pytest.raises(ValueError, match="frontier_frac"):
        SuperMimicLearner(
            MarginFakeEnv(), make_exam_config(exam_margin=True, frontier_frac=1.5), tmp_path
        )
    with pytest.raises(ValueError, match="fail_ema"):
        SuperMimicLearner(
            MarginFakeEnv(), make_exam_config(exam_margin=True, fail_ema=1.0), tmp_path
        )
    with pytest.raises(ValueError, match="exam_clip_window"):
        SuperMimicLearner(
            MarginFakeEnv(), make_exam_config(exam_margin=True, exam_clip_window=0), tmp_path
        )


def test_margin_mode_configures_the_env_and_refreshes_exam_clips_per_window(tmp_path) -> None:
    env = MarginFakeEnv()
    learner = SuperMimicLearner(env, make_exam_config(exam_margin=True), tmp_path)

    # Configured once at construction (before any capture): the command bakes
    # the frontier ratio and failure-EMA decay into its reset layout.
    assert env.margin_config == (0.5, 0.7)
    learner._advance_exam_schedule(0)  # before exam_start_iter (1): nothing
    assert env.exam_activations == []
    assert env.exam_refreshes == []
    learner._advance_exam_schedule(1)  # activation already selects the clips
    assert env.exam_activations == [4]
    assert env.exam_refreshes == []
    learner._advance_exam_schedule(249)
    assert env.exam_refreshes == []
    learner._advance_exam_schedule(250)
    assert env.exam_refreshes == [4]
    assert learner._exam_fail_ema == pytest.approx(0.42)
    learner._advance_exam_schedule(499)
    assert env.exam_refreshes == [4]
    learner._advance_exam_schedule(500)
    assert env.exam_refreshes == [4, 4]


def test_margin_fail_ema_is_logged_to_tensorboard(tmp_path) -> None:
    config = make_exam_config(exam_start_iter=0, exam_clip_window=1, exam_margin=True)
    learner = SuperMimicLearner(MarginFakeEnv(), config, tmp_path)
    learner.train(run=make_run(iterations=3), sink=_quiet_logger(tmp_path, tensorboard=True))

    accumulator = EventAccumulator(str(tmp_path))
    accumulator.Reload()
    assert "Exam/margin_fail_ema" in set(accumulator.Tags()["scalars"])
    events = accumulator.Scalars("Exam/margin_fail_ema")
    # Exams activate at iteration 0 (that activation iteration logs no
    # refresh yet); every later window-1 iteration carries the refreshed mean.
    assert [event.step for event in events] == [2, 3]
    assert all(event.value == pytest.approx(0.42) for event in events)


def test_close_releases_the_cuda_graphs_and_train_reports_the_last_period(tmp_path) -> None:
    learner = SuperMimicLearner(FakeEnv(), make_config(), tmp_path)
    reports: list[object] = []

    class Recorder:
        def start(self, run, **kwargs) -> None:
            reports.append(("start", run.iterations, kwargs))

        def on_status(self, status: str) -> None: ...
        def on_warmup_done(self) -> None: ...
        def on_checkpoint(self, path) -> None: ...
        def finish(self) -> None: ...
        def close(self) -> None: ...

        def on_iteration(self, report) -> None:
            reports.append(report)

    summary = learner.train(
        run=make_run(iterations=3, log_every=2, checkpoint_every=100), sink=Recorder()
    )

    # The row's aggregates come from the last log period (iteration 2); the counters are final.
    assert summary["completed"] is True and summary["iteration"] == 3
    assert summary["sim_steps"] == learner.sim_steps and summary["wall_time"] == learner.wall_time
    assert reports[0][0] == "start" and reports[0][1] == 3
    iterations = [report for report in reports[1:]]
    assert [report.iteration for report in iterations] == [1, 2, 3]
    assert [report.period is not None for report in iterations] == [False, True, False]
    assert set(iterations[1].period.metric_means) == set(summary) & {
        "wm_loss",
        "wm_err8",
        "pi_loss",
        "v_loss",
        "imag_rew",
        "pi_gradnorm",
        "imag_survival",
    }
    # A period's mean is the mean of the per-iteration metrics it covers.
    assert iterations[1].period.metric_means["wm_loss"] == pytest.approx(
        (iterations[0].metrics["wm_loss"] + iterations[1].metrics["wm_loss"]) / 2
    )
    assert summary["wm_loss"] == iterations[1].period.metric_means["wm_loss"]
    learner.close()  # idempotent and harmless without graphs
    learner.close()
    with pytest.raises(ValueError, match="needs a RunConfig"):
        learner.train()


def test_official_fractional_schedule_collects_each_iteration_and_updates_by_ratio(
    tmp_path,
) -> None:
    env = FakeEnv()
    config = make_config(utd=0.4, wm_window=8, collect_once_per_iteration=True)
    learner = SuperMimicLearner(env, config, tmp_path)
    wm_calls = 0
    policy_calls = 0
    wm_update = learner.wm_update
    policy_update = learner.policy_update

    def count_wm_update():
        nonlocal wm_calls
        wm_calls += 1
        return wm_update()

    def count_policy_update():
        nonlocal policy_calls
        policy_calls += 1
        return policy_update()

    learner.wm_update = count_wm_update
    learner.policy_update = count_policy_update
    learner.train(run=make_run(iterations=10, checkpoint_every=100))

    assert learner.sim_steps == 10 * env.num_envs
    assert wm_calls == policy_calls == 1


def _joint_spec():
    return {
        "policy": {"name": "joint", "version": 1, "config": {"dim": 8, "heads": 2, "ff_dim": 16}}
    }


def _joint_factory(mdp, config):
    return JointTokenPolicy(
        mdp.obs_dim,
        mdp.goal_dim,
        goal_frames=mdp.goal_frames,
        hist=mdp.history_length,
        num_joints=mdp.codec.action_dim,
        dim=8,
        heads=2,
        ff_dim=16,
        amp_dtype=config.amp_dtype,
        no_sync=config.no_sync,
    )


def test_joint_policy_training_and_resume(tmp_path) -> None:
    cfg = make_config(checkpoint_replay=True)
    spec = _joint_spec()
    learner = SuperMimicLearner(
        FakeEnv(), cfg, tmp_path, actor_factory=_joint_factory, model_spec=spec
    )

    assert isinstance(learner.opt_pi, MuonAdam)
    assert len(learner.opt_pi.muon_parameters) == 15
    learner.collect(3)
    learner.wm_update()
    metrics = learner.policy_update()
    assert all(metric.ndim == 0 and torch.isfinite(metric) for metric in metrics)
    learner.save()

    resumed = SuperMimicLearner(
        FakeEnv(), cfg, tmp_path / "resumed", actor_factory=_joint_factory, model_spec=spec
    )
    resumed.load(tmp_path / "last.pt")
    assert (resumed.buffer.size, resumed.buffer.ptr) == (learner.buffer.size, learner.buffer.ptr)
    for key, data in learner.buffer.data.items():
        torch.testing.assert_close(
            resumed.buffer.data[key][: learner.buffer.size], data[: learner.buffer.size]
        )
    checkpoint = torch.load(tmp_path / "last.pt", weights_only=True)
    torch.testing.assert_close(torch.get_rng_state(), checkpoint["rng_state"]["torch_cpu"])
    for name, value in learner.actor_module.state_dict().items():
        torch.testing.assert_close(resumed.actor_module.state_dict()[name], value)

    incompatible_spec = {"policy": {"name": "joint", "version": 1, "config": {"dim": 16}}}
    incompatible = SuperMimicLearner(
        FakeEnv(),
        make_config(),
        tmp_path / "incompatible",
        actor_factory=_joint_factory,
        model_spec=incompatible_spec,
    )
    with pytest.raises(ValueError, match="different model_spec"):
        incompatible.load(tmp_path / "last.pt")
    default_actor = SuperMimicLearner(FakeEnv(), make_config(), tmp_path / "default")
    with pytest.raises(ValueError, match="requires actor or actor_factory"):
        default_actor.load(tmp_path / "last.pt")


def test_checkpoint_can_omit_replay_and_reject_a_different_recipe(tmp_path) -> None:
    cfg = make_config()
    learner = SuperMimicLearner(
        FakeEnv(), cfg, tmp_path, actor_factory=_joint_factory, model_spec=_joint_spec()
    )
    state = learner.state_dict()
    assert "replay" not in state
    assert "rng_state" in state
    changed = SuperMimicLearner(
        FakeEnv(),
        replace(cfg, pi_batch=2 * cfg.pi_batch),
        tmp_path,
        actor_factory=_joint_factory,
        model_spec=_joint_spec(),
    )
    with pytest.raises(ValueError, match="different algo.pi_batch"):
        changed.load_state_dict(state)


class _PerStepFeatureMdp(FakeMdp):
    reward_per_step = True
    critic_features_per_step = True

    def wm_features(self, state, action, normalized_context, aux):
        features = super().wm_features(state, action, normalized_context, aux)
        self._last_critic_features = self.critic_features(state, aux, normalized_context)
        return features

    @property
    def last_critic_features(self):
        return self._last_critic_features


@pytest.mark.parametrize(
    ("compile", "no_critic", "reward_enabled", "reuse_enabled"),
    [(False, False, False, False), (True, False, True, True), (True, True, True, False)],
)
def test_task_can_require_compile_for_per_step_heads(
    tmp_path,
    compile: bool,
    no_critic: bool,
    reward_enabled: bool,
    reuse_enabled: bool,
) -> None:
    env = FakeEnv()
    env.mdp = _PerStepFeatureMdp()
    env.mdp.per_step_heads_require_compile = True
    learner = SuperMimicLearner(
        env, make_config(compile=compile, no_critic=no_critic), tmp_path / str(compile)
    )
    assert learner._reward_per_step is reward_enabled
    assert learner._reuse_critic_features is reuse_enabled


@pytest.mark.parametrize("imag_checkpoint", [False, True])
@pytest.mark.parametrize("compile", [False, True])
def test_per_step_reward_and_wm_critic_reuse_match_batched_policy_update(
    tmp_path, imag_checkpoint: bool, compile: bool
) -> None:
    cfg = make_config(pi_opt="adam", imag_checkpoint=imag_checkpoint, compile=compile)
    learners = []
    for name, mdp in (("batched", FakeMdp()), ("per_step", _PerStepFeatureMdp())):
        env = FakeEnv()
        env.mdp = mdp
        torch.manual_seed(7)
        learner = SuperMimicLearner(env, cfg, tmp_path / name, actor=LinearActor())
        torch.manual_seed(11)
        learner.collect(8)
        learners.append(learner)

    results = []
    for learner in learners:
        torch.manual_seed(17)
        results.append(learner.policy_update())

    for expected, actual in zip(results[0], results[1], strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    _assert_same_state(learners[0], learners[1])
    assert learners[0]._critic_step_inputs is None
    assert learners[1]._critic_step_inputs is not None
    assert len(learners[1]._critic_step_inputs) == cfg.horizon + 1
