"""Generic visual-parkour training entrypoint for an environment factory."""

from __future__ import annotations

import argparse
import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import torch

from unisupermimic import RunConfig, SuperMimicConfig, SuperMimicLearner, SuperMimicLogger

from ..config import (
    DEFAULT_PARKOUR16_ITERATIONS,
    VisualParkourConfig,
    iterations_for_vector_steps,
    scheduled_update_count,
    vector_steps_for_iterations,
    visual_utd,
)
from ..models.factory import build_visual_actor


def _load_factory(spec: str) -> Callable[..., Any]:
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("factory must use the form module:function")
    factory = getattr(importlib.import_module(module_name), attribute)
    if not callable(factory):
        raise TypeError(f"factory {spec!r} is not callable")
    return cast(Callable[..., Any], factory)


def build_visual_algorithm(
    env: Any,
    settings: VisualParkourConfig,
    *,
    wm_batch: int | None = None,
    wm_batches: int | None = None,
    pi_batch: int | None = None,
    horizon: int | None = None,
    wm_window: int | None = None,
) -> tuple[SuperMimicConfig, dict[str, float | int]]:
    """Build the learner contract and its physical-sample accounting."""
    effective_wm_batch = settings.wm_batch if wm_batch is None else wm_batch
    effective_wm_batches = settings.wm_batches if wm_batches is None else wm_batches
    effective_pi_batch = 4096 if pi_batch is None else pi_batch
    effective_horizon = settings.horizon if horizon is None else horizon
    effective_wm_window = settings.wm_window if wm_window is None else wm_window
    if min(effective_wm_batch, effective_wm_batches, effective_pi_batch, effective_horizon) <= 0:
        raise ValueError("batch sizes, wm_batches and horizon must be positive")
    utd = visual_utd(
        env.num_envs,
        settings,
        wm_batch=effective_wm_batch,
        wm_batches=effective_wm_batches,
        wm_window=effective_wm_window,
    )
    algorithm = SuperMimicConfig(
        buffer_steps=settings.buffer_steps,
        utd=utd,
        collect_once_per_iteration=True,
        horizon=effective_horizon,
        # The formal 4096-env workload fits without activation recomputation on
        # RTX 6000D; retaining activations removes a second full imagination pass.
        imag_checkpoint=False,
        z_dim=settings.latent_dim,
        wm_hidden=settings.wm_hidden_dims,
        policy_hidden=settings.actor_hidden_dims,
        critic_hidden=settings.critic_hidden_dims,
        wm_window=effective_wm_window,
        wm_batches=effective_wm_batches,
        wm_batch=effective_wm_batch,
        pi_batch=effective_pi_batch,
        lr=settings.learning_rate,
        lr_schedule="constant",
        pi_opt="muon",
        wm_opt="muon",
        action_noise_std=settings.action_noise_std,
        action_clip=None,
        gamma=settings.gamma,
        lam=settings.lam,
        normalize_values=False,
        amp="none",
        # Every learner graph has fixed-shape inputs at the formal workload. The
        # environment step/reset remains outside collect_graph; dynamic terrain
        # geometry therefore stays on its audited eager path.
        compile=True,
        wm_graph=True,
        policy_graph=True,
        optimizer_graph=True,
        collect_graph=True,
        stats_on_device=True,
        critic_update="graph",
    )
    accounting = {
        "num_envs": int(env.num_envs),
        "wm_batch": effective_wm_batch,
        "wm_batches": effective_wm_batches,
        "wm_window": effective_wm_window,
        "pi_batch": effective_pi_batch,
        "horizon": effective_horizon,
        "replay_ratio": settings.replay_ratio,
        "utd": utd,
        "collect_once_per_iteration": True,
        "vector_steps_per_iteration": 1.0,
        "updates_per_iteration": utd,
        "physical_transitions_per_vector_step": int(env.num_envs),
    }
    return algorithm, accounting


def train_visual(
    env: Any,
    checkpoint_dir: str | Path,
    *,
    iterations: int,
    seed: int,
    settings: VisualParkourConfig | None = None,
    wm_batch: int | None = None,
    wm_batches: int | None = None,
    pi_batch: int | None = None,
    horizon: int | None = None,
    wm_window: int | None = None,
    resume: str | Path | None = None,
    log_backend: str = "tensorboard",
    log_every: int = 10,
    checkpoint_every: int = 5000,
) -> dict[str, float | int | bool]:
    """Train a visual policy on a constructed SuperMimic environment."""
    settings = settings or VisualParkourConfig()
    if log_backend not in {"tensorboard", "none", "no_print"}:
        raise ValueError("log_backend must be 'tensorboard', 'none' or 'no_print'")
    mdp = env.supermimic_mdp
    actor = build_visual_actor(
        obs_dim=mdp.obs_dim,
        action_dim=mdp.codec.action_dim,
        history_length=mdp.history_length,
        latent_dim=settings.latent_dim,
        hidden_dims=settings.actor_hidden_dims,
        latent_bc_weight=settings.latent_bc_weight,
        feature_dim=settings.depth_feature_dim,
        no_sync=True,
    )
    algorithm, _ = build_visual_algorithm(
        env,
        settings,
        wm_batch=wm_batch,
        wm_batches=wm_batches,
        pi_batch=pi_batch,
        horizon=horizon,
        wm_window=wm_window,
    )
    learner = SuperMimicLearner(env, algorithm, checkpoint_dir, actor=actor, seed=seed)
    sink = SuperMimicLogger(
        env_name="VisualParkour",
        backend="mjwarp",
        num_envs=env.num_envs,
        log_dir=checkpoint_dir,
        console=log_backend != "no_print",
        tensorboard=log_backend == "tensorboard",
    )
    return learner.train(
        resume=resume,
        run=RunConfig(
            iterations=iterations,
            log_every=log_every,
            checkpoint_every=checkpoint_every,
        ),
        sink=sink,
    )


def main(argv: list[str] | None = None) -> None:
    """Train with a built-in PHP5/Parkour16 dataset or a custom environment factory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-factory",
        default=None,
        help="optional custom module:function returning a SuperMimicEnv; omit with --dataset",
    )
    parser.add_argument(
        "--dataset",
        choices=("php5", "parkour16"),
        default=None,
        help="built-in dataset; selects its RayCamera environment when --env-factory is omitted",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="parent directory containing the dataset's php5/ or parkour16/ directory",
    )
    parser.add_argument(
        "--asset-root",
        type=Path,
        default=None,
        help="parent directory containing parkour_g1/ assets (used with --dataset)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True,
        help="directory for checkpoints, logs, and resolved run configuration",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="full checkpoint to resume before continuing to --iterations",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="target total learner iterations; required for PHP5/custom factories unless --vector-steps is set",
    )
    parser.add_argument(
        "--vector-steps",
        type=int,
        default=None,
        help="target collected vector control steps (one step per official learner iteration)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="override the environment factory's num_envs argument",
    )
    parser.add_argument("--wm-batch", type=int, default=None)
    parser.add_argument("--wm-batches", type=int, default=None)
    parser.add_argument("--pi-batch", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--wm-window", type=int, default=None)
    parser.add_argument(
        "--log-backend",
        choices=("tensorboard", "none", "no_print"),
        default="tensorboard",
        help="match the original task logger modes (default: tensorboard)",
    )
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--checkpoint-every", type=int, default=5000)
    args = parser.parse_args(argv)
    if args.iterations is not None and args.vector_steps is not None:
        parser.error("--iterations and --vector-steps are mutually exclusive")
    if args.iterations is not None and args.iterations <= 0:
        parser.error("--iterations must be positive")
    if args.vector_steps is not None and args.vector_steps <= 0:
        parser.error("--vector-steps must be positive")
    resume_iteration = 0
    if args.resume is not None:
        if not args.resume.expanduser().is_file():
            parser.error(f"resume checkpoint does not exist: {args.resume}")
        payload = torch.load(args.resume.expanduser(), map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("iteration"), int):
            parser.error("resume checkpoint has no integer iteration")
        resume_iteration = int(payload["iteration"])
    args.checkpoint_dir.expanduser().mkdir(parents=True, exist_ok=True)
    if args.env_factory is None:
        if args.dataset is None or args.data_root is None or args.asset_root is None:
            parser.error(
                "use --dataset with --data-root and --asset-root, or provide --env-factory"
            )
        factory_spec = f"unisupermimic_g1.visual.factories:build_{args.dataset}_ray_env"
        factory_kwargs: dict[str, Any] = {
            "data_root": args.data_root,
            "asset_root": args.asset_root,
        }
    else:
        factory_spec = args.env_factory
        factory_kwargs = {}
    if args.num_envs is not None:
        factory_kwargs["num_envs"] = args.num_envs
    factory = _load_factory(factory_spec)
    env = factory(**factory_kwargs)
    settings = VisualParkourConfig()
    algorithm, accounting = build_visual_algorithm(
        env,
        settings,
        wm_batch=args.wm_batch,
        wm_batches=args.wm_batches,
        pi_batch=args.pi_batch,
        horizon=args.horizon,
        wm_window=args.wm_window,
    )
    target_vector_steps = args.vector_steps
    if args.iterations is None:
        if target_vector_steps is not None:
            iterations = iterations_for_vector_steps(
                target_vector_steps,
                algorithm.utd,
                collect_once_per_iteration=algorithm.collect_once_per_iteration,
            )
        elif args.dataset == "parkour16":
            iterations = DEFAULT_PARKOUR16_ITERATIONS
        else:
            parser.error(
                "PHP5 or a custom factory requires explicit --iterations or --vector-steps"
            )
    else:
        iterations = args.iterations
    planned_iterations = iterations - resume_iteration
    if planned_iterations <= 0:
        parser.error(
            f"--iterations={iterations} must be greater than resume iteration {resume_iteration}"
        )
    planned_vector_steps = vector_steps_for_iterations(
        planned_iterations,
        algorithm.utd,
        collect_once_per_iteration=algorithm.collect_once_per_iteration,
    )
    scheduled_updates = scheduled_update_count(
        planned_iterations,
        algorithm.utd,
        collect_once_per_iteration=algorithm.collect_once_per_iteration,
        start_iteration=resume_iteration,
    )
    run_config = {
        "run": {
            "algo": "visual_parkour",
            "dataset": args.dataset,
            "factory": factory_spec,
            "seed": args.seed,
            "backend": "mjwarp",
        },
        "config": {
            "data_root": None
            if args.data_root is None
            else str(args.data_root.expanduser().resolve()),
            "asset_root": None
            if args.asset_root is None
            else str(args.asset_root.expanduser().resolve()),
            "requested_num_envs": args.num_envs,
            "num_envs": accounting["num_envs"],
            "wm_batch": accounting["wm_batch"],
            "wm_batches": accounting["wm_batches"],
            "wm_window": accounting["wm_window"],
            "pi_batch": accounting["pi_batch"],
            "horizon": accounting["horizon"],
            "replay_ratio": accounting["replay_ratio"],
            "utd": accounting["utd"],
            "collect_once_per_iteration": accounting["collect_once_per_iteration"],
            "scheduled_updates": scheduled_updates,
            "start_iteration": resume_iteration,
            "iterations": iterations,
            "planned_iterations": planned_iterations,
            "target_vector_steps": target_vector_steps,
            "planned_vector_steps": planned_vector_steps,
            "physical_transitions": planned_vector_steps * int(accounting["num_envs"]),
            "wm_updates": scheduled_updates * int(accounting["wm_batches"]),
            "wm_transition_samples": (
                scheduled_updates
                * int(accounting["wm_batches"])
                * int(accounting["wm_batch"])
                * int(accounting["wm_window"])
            ),
            "policy_updates": scheduled_updates,
            "imagined_transitions": scheduled_updates
            * int(accounting["pi_batch"])
            * int(accounting["horizon"]),
            "log_every": args.log_every,
            "checkpoint_every": args.checkpoint_every,
            "resume": None if args.resume is None else str(args.resume.expanduser().resolve()),
            "log_backend": args.log_backend,
        },
    }
    (args.checkpoint_dir.expanduser() / "run_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )
    summary = train_visual(
        env,
        args.checkpoint_dir,
        iterations=iterations,
        seed=args.seed,
        wm_batch=args.wm_batch,
        wm_batches=args.wm_batches,
        pi_batch=args.pi_batch,
        horizon=args.horizon,
        wm_window=args.wm_window,
        resume=args.resume,
        log_backend=args.log_backend,
        log_every=args.log_every,
        checkpoint_every=args.checkpoint_every,
    )
    print(summary)


if __name__ == "__main__":
    main()
