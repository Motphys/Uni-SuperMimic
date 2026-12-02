"""Average the deployed (EMA) policy weights of several checkpoints of one run.

Weights and biases are averaged with equal weights; the observation / goal
normalizers and other non-float buffers are taken from the last checkpoint.
The evaluator reads the output like any checkpoint (a run_config.json copy is
placed next to it).

The learner's format-2 checkpoints carry the deployed policy under
``models["policy"]`` (``SuperMimicLearner.state_dict``); the earlier format-1
releases stored it under ``pi``. Both are read, and the output keeps the layout
of the checkpoints it averaged.

    uv run python tools/avg_ckpt.py --run_dir logs/lra8k_seed0 \
        --ckpts 6000,6500,7000,7500,8000 --out_dir logs/lra8k_seed0/avg
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from unisupermimic.training.learner import ALGORITHM, CHECKPOINT_FORMAT


def deployed_policy(checkpoint: dict) -> dict:
    """Return the state dict of the deployed policy: ``models["policy"]`` (format 2) or ``pi``."""
    if checkpoint.get("format") == CHECKPOINT_FORMAT:
        return checkpoint["models"]["policy"]
    return checkpoint["pi"]


def _load(path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") == CHECKPOINT_FORMAT and checkpoint.get("algorithm") != ALGORITHM:
        raise SystemExit(f"not a SuperMimic checkpoint: {path}")
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--ckpts", required=True, help="comma-separated iterations")
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()
    its = [int(x) for x in args.ckpts.split(",")]
    run_dir = args.run_dir
    out_dir = args.out_dir
    if out_dir.exists():
        raise SystemExit(f"output directory already exists: {out_dir}")
    checkpoints = [_load(run_dir / f"ckpt_{it:06d}.pt") for it in its]
    last = checkpoints[-1]
    deployed = deployed_policy(last)

    def keep(key: str) -> bool:
        return ("_norm." in key) or not torch.is_floating_point(deployed[key])

    averaged: dict[str, torch.Tensor] = {}
    for key, value in deployed.items():
        if keep(key):
            averaged[key] = value.clone()
        else:
            averaged[key] = (
                torch.stack([deployed_policy(c)[key].float() for c in checkpoints])
                .mean(0)
                .to(value.dtype)
            )
    out_dir.mkdir(parents=True)
    for snapshot_name in ("run_config.json", "args.json"):
        source = run_dir / snapshot_name
        if source.is_file():
            shutil.copy(source, out_dir / snapshot_name)
    if last.get("format") == CHECKPOINT_FORMAT:
        # The averaged weights are the deployed policy; everything else (the live
        # policy, the world model, the critic, the run metadata) comes from the last
        # checkpoint as before.
        out = dict(
            last,
            models={**last["models"], "policy": averaged},
            averaged_from=its,
            averaged_run=str(run_dir),
        )
    else:
        out = dict(last, pi=averaged, averaged_from=its, averaged_run=str(run_dir))
    torch.save(out, out_dir / f"ckpt_{its[-1]:06d}.pt")
    with (out_dir / "avg_info.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "run_dir": str(run_dir),
                "ckpts": its,
                "kept_from_last": [k for k in averaged if keep(k)],
            },
            stream,
            indent=1,
        )
    print(f"averaged {len(its)} checkpoints -> {out_dir}/ckpt_{its[-1]:06d}.pt")


if __name__ == "__main__":
    main()
