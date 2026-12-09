"""Hydra and checkpoint routing tests for the SuperMimic entrypoint."""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf
from unilab.base import registry
from unilab.base.config_adapter import EnvConfigAdapter
from unilab.base.config_materialization import apply_cfg_overrides
from unilab.envs.manager_based_rl_env import ManagerBasedRlEnvCfg

import unisupermimic_g1.scripts.train_supermimic as train_supermimic
from unisupermimic import RunConfig, SuperMimicConfig
from unisupermimic.joint_attention import JointAttentionConfig
from unisupermimic_g1.asset_paths import DEFAULT_MODEL, DEFAULT_SCENE
from unisupermimic_g1.env import SUPPORTED_BACKENDS
from unisupermimic_g1.scripts.train_supermimic import (
    _motion_count,
    build_env_override,
    build_learner_config,
    build_run_config,
    cli,
    main,
    resolve_supermimic_checkpoint,
)
from unisupermimic_g1.sim2sim import extract_contract_snapshot, restore_contract


def _compose(backend: str = "mjwarp", *, recipe: str = "config") -> Any:
    root = Path(__file__).resolve().parents[3]
    conf_dir = root / "tasks" / "src" / "unisupermimic_g1" / "conf" / "supermimic"
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(conf_dir), version_base="1.3"):
        return compose(recipe, overrides=[f"task=g1_super_mimic/{backend}"])


def test_joint_attention_cli_accepts_hydra_overrides(monkeypatch, capsys) -> None:
    args = ["unisupermimic-train", "joint-attention", "--cfg", "job", "algo.iterations=8000"]
    monkeypatch.setattr(sys, "argv", args)
    cli()
    cfg = OmegaConf.create(capsys.readouterr().out)
    assert cfg.algo.policy_type == "joint"
    assert cfg.algo.iterations == 8000


def test_joint_boneseed_training_recipe() -> None:
    cfg = _compose(recipe="joint_attention")
    algo = build_learner_config(cfg)
    run = build_run_config(cfg)
    assert isinstance(algo, JointAttentionConfig)
    assert (algo.policy_type, algo.joint_dim, algo.joint_heads, algo.joint_ff_dim) == (
        "joint",
        192,
        4,
        384,
    )
    assert (algo.lr, algo.pi_ema, algo.pi_opt, algo.wm_opt) == (0.00105, 0.995, "muon", "muon")
    assert (run.iterations, run.checkpoint_every, algo.checkpoint_replay) == (4000, 2000, False)
    assert (cfg.algo.seed, cfg.env.seed, cfg.algo.num_envs) == (0, 0, 4096)
    assert cfg.env.commands.motion.motion_files == ["data/library/bones_seed_compact.pt"]


def test_joint_attention_recipe_can_select_mlp() -> None:
    cfg = _compose(recipe="joint_attention")
    cfg.algo.policy_type = "mlp"
    learner_cfg = build_learner_config(cfg)
    assert type(learner_cfg) is SuperMimicConfig
    assert learner_cfg.lr == cfg.algo.lr


def test_eval_restores_joint_attention_contract_into_default_config() -> None:
    default = _compose()
    assert type(build_learner_config(default)) is SuperMimicConfig
    snapshot = extract_contract_snapshot(_compose(recipe="joint_attention"))
    restore_contract(default, snapshot)
    assert extract_contract_snapshot(default) == snapshot


@pytest.mark.parametrize("backend", SUPPORTED_BACKENDS)
def test_owner_materializes_complete_task(backend: str) -> None:
    cfg = _compose(backend)
    override = EnvConfigAdapter(cfg, root_dir=Path.cwd()).build_task_env_cfg_override()
    registry.ensure_registries()
    env_cfg = registry.materialize_env_config("G1SuperMimic")
    assert isinstance(env_cfg, ManagerBasedRlEnvCfg)
    apply_cfg_overrides(env_cfg, override)
    env_cfg.validate()

    assert cfg.training.sim_backend == backend
    assert len(env_cfg.commands["motion"].motion_files) == 40
    assert env_cfg.sim_dt == pytest.approx(0.005)
    assert env_cfg.ctrl_dt == pytest.approx(0.02)
    assert env_cfg.scale_rewards_by_dt is False
    assert env_cfg.auto_reset is True
    assert env_cfg.mjwarp_nconmax == (128 if backend == "mjwarp" else None)
    assert env_cfg.mjwarp_njmax == (500 if backend == "mjwarp" else None)
    assert env_cfg.commands["motion"].goal_frames == 10
    assert env_cfg.rewards["tracking"].weight == pytest.approx(1.0)
    for event_name in ("startup_context", "reset_context"):
        # Since unilab 1.6.0 every backend (motrix included) inherits the
        # default friction randomization from the base task.
        randomize_friction = env_cfg.events[event_name].params.get("randomize_friction", True)
        assert randomize_friction is True


def test_backend_owners_have_identical_sim2sim_contracts() -> None:
    snapshots = [extract_contract_snapshot(_compose(backend)) for backend in SUPPORTED_BACKENDS]

    assert snapshots == [snapshots[0]] * len(SUPPORTED_BACKENDS)


def test_learner_config_uses_algorithm_dataclass_fields() -> None:
    cfg = _compose()
    # The former ``test_hidden_dims`` override is gone; the policy width comes
    # from ``algo.policy_hidden`` alone now.
    OmegaConf.update(cfg, "algo.policy_hidden", [32, 16])

    learner_cfg = build_learner_config(cfg)

    # Run controls are built as a RunConfig; the goal window and the history length
    # are the command term's settings, read by the learner from the MDP contract.
    assert build_run_config(cfg).iterations == 8000
    assert learner_cfg.pi_opt == "muon"
    assert learner_cfg.wm_opt == "muon"
    assert cfg.env.commands.motion.goal_frames == 10
    assert cfg.env.commands.motion.history_length == 10
    assert learner_cfg.wm_window == 8
    assert learner_cfg.horizon == 32
    assert type(learner_cfg) is SuperMimicConfig
    assert learner_cfg.policy_hidden == (32, 16)
    assert not hasattr(learner_cfg, "num_envs")


@pytest.mark.parametrize("structured", [True, False])
def test_structured_world_model_flag_is_a_command_term_setting(structured: bool) -> None:
    cfg = _compose()
    OmegaConf.update(cfg, "env.commands.motion.wm_structured", structured)

    # ``wm_structured`` selects the task codec: it is set on the command term and
    # reaches the environment directly, not through the learner.
    assert build_env_override(cfg)["commands"]["motion"]["wm_structured"] is structured
    assert OmegaConf.select(cfg, "algo.wm_structured") is None
    assert not hasattr(build_learner_config(cfg), "wm_structured")


def test_task_settings_live_in_the_command_term_only() -> None:
    # The earlier releases kept the goal window, the history length and the codec
    # flag as learner settings under ``algo`` and checked them against the command
    # term by hand. They are the command term's alone now: one place to set them,
    # and the env's goal observation follows the same window.
    cfg = _compose()
    OmegaConf.update(cfg, "env.commands.motion.goal_frames", 5)

    override = build_env_override(cfg)
    assert override["commands"]["motion"]["goal_frames"] == 5
    assert override["observations"]["future"]["terms"]["goal"]["params"]["num_frames"] == 5
    for name in ("goal_frames", "hist", "wm_structured"):
        assert OmegaConf.select(cfg, f"algo.{name}") is None


def test_eval_override_only_changes_evaluation_lifecycle() -> None:
    cfg = _compose()
    override = build_env_override(cfg, eval_mode=True)

    assert override["commands"]["motion"]["eval_mode"] is True
    assert override["commands"]["motion"]["reset_noise"] is False
    assert override["auto_reset"] is True
    assert override["observations"]["policy"]["enable_corruption"] is False
    assert cfg.env.commands.motion.eval_mode is False
    assert cfg.env.commands.motion.reset_noise is True


def test_default_models_resolve_to_installed_package_outside_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = _compose("mujoco")

    override = build_env_override(cfg)

    assert override["scene"]["model_file"] == str(DEFAULT_SCENE)
    assert override["commands"]["motion"]["mjcf_path"] == str(DEFAULT_MODEL)
    assert DEFAULT_SCENE.is_file()
    assert DEFAULT_MODEL.is_file()
    assert cfg.env.scene.model_file.startswith("tasks/")
    assert cfg.env.commands.motion.mjcf_path.startswith("tasks/")


def test_custom_model_paths_are_preserved(tmp_path: Path) -> None:
    scene = tmp_path / "custom_scene.xml"
    model = tmp_path / "custom_model.xml"
    cfg = _compose("mujoco")
    OmegaConf.update(cfg, "env.scene.model_file", str(scene))
    OmegaConf.update(cfg, "env.commands.motion.mjcf_path", str(model))

    override = build_env_override(cfg)

    assert override["scene"]["model_file"] == str(scene)
    assert override["commands"]["motion"]["mjcf_path"] == str(model)


def test_motion_count_reads_compact_metadata(tmp_path: Path) -> None:
    cfg = _compose()
    path = tmp_path / "compact.pt"
    torch.save(
        {
            "ref": torch.zeros((5, 71), dtype=torch.float16),
            "names": ["first", "second"],
            "starts": [0, 2],
            "lengths": [2, 3],
        },
        path,
    )
    OmegaConf.update(cfg, "env.commands.motion.motion_files", [str(path)])

    assert _motion_count(cfg) == 2


@pytest.mark.parametrize(
    ("backend", "expected"),
    [("mujoco", "cuda:3"), ("motrix", "cuda:3"), ("mjwarp", None)],
)
def test_collector_tensor_device_auto_follows_learner_device(
    backend: str, expected: str | None
) -> None:
    override = build_env_override(_compose(backend), learner_device="cuda:3")

    assert override.get("collector_tensor_device") == expected


def test_collector_tensor_device_auto_routes_cpu_learner_to_cpu() -> None:
    override = build_env_override(_compose("mujoco"), learner_device="cpu")

    assert override["collector_tensor_device"] == "cpu"


def test_collector_tensor_device_auto_is_noop_without_learner_device() -> None:
    assert "collector_tensor_device" not in build_env_override(_compose("mujoco"))


def test_collector_tensor_device_explicit_training_value_wins() -> None:
    cfg = _compose("mujoco")
    OmegaConf.update(cfg, "training.collector_tensor_device", "cuda")

    override = build_env_override(cfg, learner_device="cpu")

    assert override["collector_tensor_device"] == "cuda"


def test_training_rejects_mismatched_mdp_discount() -> None:
    cfg = _compose()
    OmegaConf.update(cfg, "algo.gamma", 0.98)
    with pytest.raises(ValueError, match="algo.gamma == env.commands.motion.gamma"):
        main(cfg)


def test_training_forwards_actor_factory_model_spec_and_sink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _compose()
    cfg.algo.resume = False

    def factory(mdp, config):
        return None

    model_spec = {"policy": {"name": "custom", "version": 1, "config": {}}}
    sink = object()
    calls = {}

    class FakeEnv:
        num_envs = 2

        def __init__(self):
            self.backend = SimpleNamespace(close=lambda: None)

        def close(self):
            pass

    class FakeLearner:
        def __init__(self, env, config, checkpoint_dir, **kwargs):
            calls["learner"] = kwargs

        def train(self, **kwargs):
            calls["train"] = kwargs
            return {"completed": True}

        def close(self):
            pass

    monkeypatch.setattr(train_supermimic, "ensure_registries", lambda: None)
    monkeypatch.setattr(train_supermimic, "build_env_override", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        train_supermimic,
        "apply_configured_training_seed",
        lambda *args, **kwargs: SimpleNamespace(to_dict=lambda: {}),
    )
    monkeypatch.setattr(train_supermimic, "get_default_device", lambda: "cpu")
    monkeypatch.setattr(train_supermimic, "configure_backend_process_device", lambda *args: None)
    monkeypatch.setattr(train_supermimic, "resolve_run_log_dir", lambda cfg: tmp_path)
    monkeypatch.setattr(train_supermimic, "write_run_config_snapshot", lambda *args, **kwargs: None)
    monkeypatch.setattr(train_supermimic, "create_env", lambda *args, **kwargs: FakeEnv())
    monkeypatch.setattr(train_supermimic, "SuperMimicLearner", FakeLearner)
    monkeypatch.setattr(
        train_supermimic,
        "build_logger",
        lambda *args, **kwargs: pytest.fail("a supplied sink replaces build_logger"),
    )
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)

    train_supermimic.main(cfg, actor_factory=factory, model_spec=model_spec, sink=sink)

    assert calls["learner"]["actor_factory"] is factory
    assert calls["learner"]["model_spec"] is model_spec
    assert calls["train"]["sink"] is sink
    assert calls["train"]["resume"] is None


def test_checkpoint_resolver_supports_resume_and_numbered_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _compose()
    run_dir = tmp_path / "logs" / "supermimic" / "G1SuperMimic" / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "last.pt").touch()
    (run_dir / "ckpt_002000.pt").touch()
    monkeypatch.chdir(tmp_path)
    cfg.training.log_root = str(tmp_path / "logs" / "supermimic")
    cfg.algo.load_run = "run"

    cfg.algo.checkpoint = -1
    assert resolve_supermimic_checkpoint(cfg) == run_dir / "last.pt"
    cfg.algo.checkpoint = 2000
    assert resolve_supermimic_checkpoint(cfg) == run_dir / "ckpt_002000.pt"
    cfg.algo.checkpoint = "missing.pt"
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        resolve_supermimic_checkpoint(cfg)


def test_launch_overhead_switches_default_to_auto_in_the_task_config() -> None:
    cfg = _compose()
    learner_cfg = build_learner_config(cfg)
    # ``None`` / ``"auto"`` follow the device (on for a CUDA device); the C++ inductor
    # wrapper stays opt-in. Every switch must be spelled in the owner config.
    expected = {
        "critic_update": "auto",
        "wm_graph": None,
        "policy_graph": None,
        "optimizer_graph": None,
        "collect_graph": None,
        "stats_on_device": None,
        "inductor_cpp_wrapper": False,
    }
    assert {name: getattr(learner_cfg, name) for name in expected} == expected
    assert {name: OmegaConf.select(cfg, f"algo.{name}") for name in expected} == expected
    assert OmegaConf.select(cfg, "algo.log_backend") == "tensorboard"


def test_unknown_algo_key_is_an_error_not_a_silent_default() -> None:
    # Hydra's struct mode already rejects a typo in a composed config; the builder
    # guards on its own for configs that were assembled without it. The task-side
    # keys of the earlier releases (``goal_frames``, ``hist``, ``wm_structured``)
    # moved to ``env.commands.motion`` and are errors under ``algo`` now.
    for key, value in (
        ("wm_batc", 8),
        ("test_hidden_dims", [8, 8]),
        ("goal_frames", 5),
        ("hist", 5),
        ("wm_structured", False),
    ):
        cfg = DictConfig({"algo": {"lr": 1e-3, key: value}})
        with pytest.raises(ValueError, match=rf"Unknown algo keys \['{key}'\]"):
            build_learner_config(cfg)


def test_app_level_algo_keys_are_not_learner_settings() -> None:
    cfg = _compose()
    learner_cfg = build_learner_config(cfg)
    for name in ("iterations", "log_every", "ckpt_every", "log_backend"):
        assert not hasattr(learner_cfg, name), name
    assert build_run_config(cfg) == RunConfig(iterations=8000, log_every=50, checkpoint_every=2000)
