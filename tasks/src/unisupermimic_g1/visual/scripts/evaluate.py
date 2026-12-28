"""Evaluate a light ``ckpt_*.pt`` on the held-out Parkour16 clips.

Clock and commander modes play each clip once on terrain variant 8 with the
deployed 100% vision policy. Commander mode follows robot progress and advances
the environment scoring reference through its public evaluation-only hook.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn

from unisupermimic import ALGORITHM, CHECKPOINT_FORMAT, SuperMimicConfig
from unisupermimic.contracts import spec_mismatches, task_spec
from unisupermimic_g1.architectures import actor_factory_for_spec, model_spec_from_checkpoint

from ..evaluation import (
    CommanderActorRunner,
    CommanderCfg,
    VisualActorRunner,
    evaluate_clock,
    evaluate_commander,
)
from .train import _load_factory

_LIGHT_CHECKPOINT = re.compile(r"ckpt_[0-9]+[.]pt$")


def load_deployed_policy(target: Any, checkpoint: Mapping[str, Any]) -> None:
    """Load the checkpoint's deployed (EMA when trained with EMA) actor weights."""
    models = checkpoint.get("models")
    if not isinstance(models, Mapping) or "policy" not in models:
        raise ValueError("checkpoint does not contain models.policy")
    actor = getattr(target, "actor_module", target)
    pi_avg = getattr(target, "pi_avg", None)
    if pi_avg is not None:
        actor = pi_avg.module
    if not isinstance(actor, nn.Module):
        raise TypeError("policy target must be an nn.Module or learner-like object")
    actor.load_state_dict(models["policy"])


def load_light_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load and validate a numbered optimizer-free SuperMimic checkpoint."""
    checkpoint_path = Path(path).expanduser()
    if not _LIGHT_CHECKPOINT.fullmatch(checkpoint_path.name):
        raise ValueError("official evaluation requires a numbered light ckpt_*.pt file")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint payload must be a mapping")
    if checkpoint.get("format") != CHECKPOINT_FORMAT or checkpoint.get("algorithm") != ALGORITHM:
        raise ValueError(
            f"not a SuperMimic checkpoint of format {CHECKPOINT_FORMAT} "
            f"(format={checkpoint.get('format')!r}, algorithm={checkpoint.get('algorithm')!r})"
        )
    if "optimizers" in checkpoint:
        raise ValueError("official evaluation requires the light checkpoint without optimizers")
    if not isinstance(checkpoint.get("config"), dict):
        raise ValueError("checkpoint does not contain its algorithm config")
    return checkpoint


def build_deployed_actor(env: Any, checkpoint: Mapping[str, Any]) -> nn.Module:
    """Rebuild the visual actor from checkpoint shape settings and load EMA weights."""
    config = checkpoint["config"]
    mdp = env.supermimic_mdp
    depth = getattr(mdp, "depth", None)
    depth_config = getattr(depth, "config", None)
    if (
        depth_config is None
        or not hasattr(depth_config, "height")
        or not hasattr(depth_config, "width")
    ):
        raise TypeError("visual MDP depth backend must expose its image shape")
    model_spec = model_spec_from_checkpoint(checkpoint)
    actor = actor_factory_for_spec(model_spec)(
        mdp,
        SuperMimicConfig(
            amp=str(config.get("amp", "none")),
            no_sync=bool(config.get("no_sync", False)),
        ),
    ).to(env.device)
    actor.set_slot_mix({"motion": 0.0, "vision": 1.0})
    # Goal production and actor routing share the same contiguous slot contract.
    # Evaluation deploys vision-only, so every row must render depth as well.
    mdp.motion_share = 0.0
    load_deployed_policy(actor, checkpoint)
    actor.eval()

    saved_task = checkpoint.get("task")
    if not isinstance(saved_task, dict):
        raise ValueError("checkpoint does not contain its task contract")
    mismatches = spec_mismatches(saved_task, task_spec(mdp, actor=actor))
    if mismatches:
        raise ValueError(
            "checkpoint was trained on another task contract: " + "; ".join(mismatches)
        )
    return actor


def evaluate_checkpoint(
    env: Any,
    checkpoint: Mapping[str, Any],
    *,
    mode: str,
    video_clip: str | None = None,
    video_output: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate one already-loaded light checkpoint in the requested official mode."""
    if mode not in {"clock", "commander"}:
        raise ValueError("mode must be 'clock' or 'commander'")
    actor = build_deployed_actor(env, checkpoint)
    action_clip = checkpoint["config"].get("action_clip")
    if mode == "clock":
        runner = VisualActorRunner(
            actor,
            env.supermimic_mdp,
            env.num_envs,
            device=env.device,
            action_clip=action_clip,
        )
        result = cast(
            dict[str, Any],
            evaluate_clock(env, runner, video_clip=video_clip, video_output=video_output),
        )
    else:
        command = getattr(env, "visual_command", None)
        if command is None:
            raise TypeError("commander evaluation requires env.visual_command")
        commander_runner = CommanderActorRunner(
            actor,
            env.supermimic_mdp,
            command,
            env.num_envs,
            cfg=CommanderCfg(),
            device=env.device,
            action_clip=action_clip,
        )
        result = evaluate_commander(
            env,
            commander_runner,
            video_clip=video_clip,
            video_output=video_output,
        )
    result.update(
        {
            "checkpoint_iteration": int(checkpoint["iteration"]),
            "checkpoint_format": int(checkpoint["format"]),
        }
    )
    return result


def main(argv: list[str] | None = None) -> None:
    """Construct an evaluation env, load a light checkpoint, and write JSON results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-factory",
        default=None,
        help="optional module:function returning a held-out eval environment",
    )
    parser.add_argument("--dataset", choices=("php5", "parkour16"), default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--asset-root", type=Path, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=("clock", "commander"), default="clock")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.run_dir is not None:
        run_config_path = args.run_dir.expanduser() / "run_config.json"
        if not run_config_path.is_file():
            parser.error(f"run directory has no run_config.json: {run_config_path}")
        payload = json.loads(run_config_path.read_text(encoding="utf-8"))
        run_meta = payload.get("run", {})
        saved_config = payload.get("config", {})
        args.dataset = args.dataset or run_meta.get("dataset")
        args.data_root = args.data_root or (
            Path(saved_config["data_root"]) if saved_config.get("data_root") else None
        )
        args.asset_root = args.asset_root or (
            Path(saved_config["asset_root"]) if saved_config.get("asset_root") else None
        )
        args.num_envs = args.num_envs or saved_config.get("num_envs")

    if args.env_factory is None:
        if args.dataset is None or args.data_root is None:
            parser.error("use --dataset with --data-root, or provide --env-factory")
        factory_spec = f"unisupermimic_g1.visual.factories:build_{args.dataset}_ray_eval_env"
        factory_kwargs: dict[str, Any] = {
            "data_root": args.data_root,
            "asset_root": args.asset_root,
        }
    else:
        factory_spec = args.env_factory
        factory_kwargs = {}
    if args.num_envs is not None:
        factory_kwargs["num_envs"] = args.num_envs
    checkpoint = load_light_checkpoint(args.checkpoint)
    env = _load_factory(factory_spec)(**factory_kwargs)
    try:
        result = evaluate_checkpoint(env, checkpoint, mode=args.mode)
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()
    args.output.expanduser().parent.mkdir(parents=True, exist_ok=True)
    args.output.expanduser().write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "per_clip"}, indent=2))


if __name__ == "__main__":
    main()
