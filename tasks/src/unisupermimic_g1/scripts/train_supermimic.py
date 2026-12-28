"""Training entrypoint of the G1 SuperMimic task: the library learner on this task's environment."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from unilab.base.config_adapter import EnvConfigAdapter, create_env
from unilab.base.process_device import (
    apply_collector_tensor_device_override,
    configure_backend_process_device,
)
from unilab.training import ensure_registries, get_log_root, resolve_run_log_dir
from unilab.training.experiment import write_run_config_snapshot
from unilab.training.seed import apply_configured_training_seed
from unilab.training.tensor_runtime import (
    resolve_recorded_collector_tensor_device,
    select_collector_tensor_device,
)
from unilab.utils.checkpoint import get_latest_run, normalize_checkpoint_value
from unilab.utils.device import get_default_device

from unisupermimic import (
    ActorFactory,
    RunConfig,
    SuperMimicConfig,
    SuperMimicLearner,
    SuperMimicLogger,
    TrainingSink,
)
from unisupermimic_g1.architectures import (
    actor_factory_for_spec,
    architecture_algo_fields,
    get_architecture,
    model_spec_from_config,
)
from unisupermimic_g1.asset_paths import (
    resolve_mjcf_path,
    resolve_scene_path,
    resolve_visual_mjcf_path,
    resolve_visual_scene_path,
)
from unisupermimic_g1.motion import compact_motion_clip_count
from unisupermimic_g1.sim2sim import extract_contract_snapshot

# ``algo.*`` keys of this application that are not learner settings: the run controls
# (mapped to ``RunConfig``) and checkpoint selection. The task's own settings (goal
# window, history length, codec) live under ``env.commands.motion`` and reach the
# learner through the environment's MDP contract.
APP_ALGO_KEYS = frozenset(
    {
        "algo",
        "algo_log_name",
        "load_run",
        "checkpoint",
        "resume",
        "seed",
        "num_envs",
        "iterations",
        "log_every",
        "ckpt_every",
        "log_backend",
        "replay_ratio",
    }
)
HIDDEN_WIDTH_FIELDS = ("wm_hidden", "policy_hidden", "critic_hidden")


def build_learner_config(cfg: DictConfig) -> SuperMimicConfig:
    """Collect the learner settings from ``cfg.algo``; an unknown key is a typo, not a default."""
    raw = OmegaConf.to_container(cfg.algo, resolve=True)
    if not isinstance(raw, dict):
        raise TypeError("cfg.algo must resolve to a mapping")
    policy_type = raw.pop("policy_type", "mlp")
    get_architecture(str(policy_type))
    names = {field.name for field in fields(SuperMimicConfig)}
    # Inactive fields of another registered architecture are allowed in a shared recipe.
    known = names | set(architecture_algo_fields())
    unknown = sorted(str(key) for key in set(raw) - known - APP_ALGO_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown algo keys {unknown}; see SuperMimicConfig and {sorted(APP_ALGO_KEYS)}"
        )
    values = {name: raw[name] for name in names if name in raw}
    for name in HIDDEN_WIDTH_FIELDS:
        if values.get(name) is not None:
            values[name] = tuple(values[name])
    return SuperMimicConfig(**values)


def build_run_config(cfg: DictConfig) -> RunConfig:
    return RunConfig(
        iterations=int(cfg.algo.iterations),
        log_every=int(cfg.algo.log_every),
        checkpoint_every=int(cfg.algo.ckpt_every),
    )


def build_logger(
    cfg: DictConfig, *, env_name: str, num_envs: int, log_dir: Path
) -> SuperMimicLogger:
    mode = str(cfg.algo.log_backend)
    if mode not in ("tensorboard", "none", "no_print"):
        raise ValueError(f"log_backend must be 'tensorboard', 'none' or 'no_print', got {mode!r}")
    return SuperMimicLogger(
        env_name=env_name,
        backend=str(cfg.training.sim_backend),
        num_envs=num_envs,
        log_dir=log_dir,
        console=mode != "no_print",
        tensorboard=mode == "tensorboard",
    )


def build_env_override(
    cfg: DictConfig, *, eval_mode: bool = False, learner_device: str | None = None
) -> dict[str, Any]:
    override: dict[str, Any] = EnvConfigAdapter(
        cfg, root_dir=Path.cwd()
    ).build_task_env_cfg_override()
    scene = dict(override["scene"])
    visual_task = str(cfg.training.task_name) == "VisualParkourG1"
    scene["model_file"] = (
        resolve_visual_scene_path(scene["model_file"])
        if visual_task
        else resolve_scene_path(scene["model_file"])
    )
    override["scene"] = scene
    commands = dict(override["commands"])
    motion = dict(commands["motion"])
    motion["mjcf_path"] = (
        resolve_visual_mjcf_path(motion["mjcf_path"])
        if visual_task
        else resolve_mjcf_path(motion["mjcf_path"])
    )
    commands["motion"] = motion
    override["commands"] = commands
    override = apply_collector_tensor_device_override(
        override,
        str(cfg.training.sim_backend),
        collector_tensor_device=select_collector_tensor_device(cfg),
        learner_device=learner_device,
    )
    if not eval_mode:
        return override
    motion["eval_mode"] = True
    motion["reset_noise"] = False
    override["auto_reset"] = True
    # Deterministic evaluation keeps the selected-row reset lifecycle: the
    # fixed-shape autoreset draws RNG every step (steps without a done row
    # included), which changes the eval reproducibility contract. Since
    # unilab 1.6.0rc1 this single switch covers the whole fixed-shape chain.
    override["autoreset_cuda_graph"] = False
    return override


def resolve_supermimic_checkpoint(cfg: DictConfig) -> Path:
    root_dir = Path.cwd()
    task_log_root: Path = get_log_root(root_dir, cfg) / str(cfg.training.task_name)
    selected_run = str(cfg.algo.load_run)
    run_dir: Path | None
    if selected_run == "-1":
        run_dir = get_latest_run(task_log_root)
    else:
        candidate = Path(selected_run).expanduser()
        if not candidate.exists():
            candidate = task_log_root / selected_run
        run_dir = candidate
    if run_dir is None:
        raise FileNotFoundError(f"No SuperMimic run found under {task_log_root}")
    if run_dir.is_file():
        return run_dir
    if not run_dir.is_dir():
        raise FileNotFoundError(f"SuperMimic run does not exist: {run_dir}")
    checkpoint: str | None = normalize_checkpoint_value(
        OmegaConf.select(cfg, "algo.checkpoint", default=-1)
    )
    if checkpoint is None:
        path = run_dir / "last.pt"
    elif checkpoint.isdigit():
        path = run_dir / f"ckpt_{int(checkpoint):06d}.pt"
    else:
        path = run_dir / checkpoint
    if not path.is_file():
        raise FileNotFoundError(f"SuperMimic checkpoint does not exist: {path}")
    return path


def _motion_count(cfg: DictConfig) -> int:
    files = OmegaConf.select(cfg, "env.commands.motion.motion_files")
    if files is None or len(files) == 0:
        raise ValueError("SuperMimic evaluation requires a nonempty motion library")
    if len(files) == 1 and str(files[0]).endswith(".pt"):
        return compact_motion_clip_count(str(files[0]))
    return len(files)


def _close_env(env: Any) -> None:
    env.close()
    env.backend.close()


def main(
    cfg: DictConfig,
    *,
    actor_factory: ActorFactory | None = None,
    model_spec: dict[str, Any] | None = None,
    sink: TrainingSink | None = None,
) -> None:
    """Train G1 with optional downstream policy construction and reporting."""
    ensure_registries()
    resolved_model_spec = model_spec if model_spec is not None else model_spec_from_config(cfg)
    OmegaConf.update(cfg, "model_spec", resolved_model_spec, merge=False, force_add=True)
    if actor_factory is None:
        actor_factory = actor_factory_for_spec(resolved_model_spec)
    learner_config = build_learner_config(cfg)
    run = build_run_config(cfg)
    visual_task = str(cfg.training.task_name) == "VisualParkourG1"
    if visual_task:
        from unisupermimic_g1.visual.config import VisualParkourConfig, visual_utd
        from unisupermimic_g1.visual.unilab_env import register_visual_env_task

        register_visual_env_task(str(cfg.training.sim_backend))
        visual = VisualParkourConfig(
            wm_batch=int(cfg.algo.wm_batch),
            wm_batches=int(cfg.algo.wm_batches),
            wm_window=int(cfg.algo.wm_window),
            horizon=int(cfg.algo.horizon),
            replay_ratio=float(cfg.algo.replay_ratio),
        )
        learner_config = replace(
            learner_config,
            utd=visual_utd(int(cfg.algo.num_envs), visual),
            collect_once_per_iteration=True,
        )
        OmegaConf.update(cfg, "algo.utd", learner_config.utd, merge=False)
    if learner_config.gamma != float(cfg.env.commands.motion.gamma):
        raise ValueError("SuperMimic requires algo.gamma == env.commands.motion.gamma")
    seed_info = apply_configured_training_seed(cfg, torch_runtime=True, cuda=True)
    device = get_default_device()
    bound_device = configure_backend_process_device(str(cfg.training.sim_backend), device)
    if bound_device is not None:
        device = bound_device
    checkpoint = resolve_supermimic_checkpoint(cfg) if cfg.algo.resume else None
    env_override = build_env_override(cfg, eval_mode=False, learner_device=str(device))
    if checkpoint is not None:
        log_dir = checkpoint.parent
    else:
        log_dir = Path(resolve_run_log_dir(cfg))
        write_run_config_snapshot(
            log_dir,
            run_metadata={
                "algo": "supermimic",
                "task": str(cfg.training.task_name),
                "sim_backend": str(cfg.training.sim_backend),
                "device": str(device),
                "collector_tensor_device": resolve_recorded_collector_tensor_device(
                    str(cfg.training.sim_backend), env_override
                ),
                "seed": seed_info.to_dict(),
            },
            full_cfg=cfg,
            contract_snapshot=extract_contract_snapshot(cfg),
        )
    # The learner settings of this run, for the analysis tools that read them.
    (log_dir / "args.json").write_text(
        json.dumps(asdict(learner_config), indent=2), encoding="utf-8"
    )

    env = None
    learner = None
    try:
        if visual_task:
            from unisupermimic_g1.visual.unilab_env import build_visual_env_from_config

            env = build_visual_env_from_config(
                cfg,
                num_envs=int(cfg.algo.num_envs),
                backend=str(cfg.training.sim_backend),
                learner_device=str(device),
            )
            if int(env.num_envs) != int(cfg.algo.num_envs):
                raise ValueError("visual environment returned a different environment count")
        else:
            env = create_env(
                cfg,
                num_envs=int(cfg.algo.num_envs),
                env_cfg_override=env_override,
            )
        # TF32 pays off for fp32 training only; under bf16 autocast the heavy GEMMs
        # already run in bf16. The library leaves torch's process-wide state alone.
        torch.backends.cuda.matmul.allow_tf32 = learner_config.amp == "none"
        torch.backends.cudnn.allow_tf32 = True
        learner = SuperMimicLearner(
            env,
            learner_config,
            log_dir,
            device=str(device),
            actor_factory=actor_factory,
            model_spec=resolved_model_spec,
            seed=int(cfg.algo.seed),
        )
        summary = learner.train(
            resume=checkpoint,
            run=run,
            sink=(
                sink
                if sink is not None
                else build_logger(
                    cfg, env_name=type(env).__name__, num_envs=env.num_envs, log_dir=log_dir
                )
            ),
        )
        print(json.dumps(summary, indent=2))
    finally:
        if learner is not None:
            learner.close()
        if env is not None:
            _close_env(env)


@hydra.main(version_base="1.3", config_path="../conf/supermimic", config_name="config")
def hydra_main(cfg: DictConfig) -> None:
    main(cfg)


def cli() -> None:
    """Select the optional positional recipe before Hydra parses its flags and overrides."""
    if sys.argv[1:2] == ["joint-attention"]:
        sys.argv[1:2] = ["--config-name", "joint_attention"]
    if "--help" in sys.argv[1:] or "-h" in sys.argv[1:]:
        print("Usage: unisupermimic-train [joint-attention] [Hydra options and overrides]\n")
    hydra_main()


if __name__ == "__main__":
    cli()
