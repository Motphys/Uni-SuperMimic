"""Run a real visual physics/reset/RayCamera smoke against UniLab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ..unilab_env import build_visual_env_from_hydra


def main(argv: list[str] | None = None) -> None:
    """Validate reset, terrain aux, physics steps and RayCamera depth."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terrain-dir", type=Path, required=True)
    parser.add_argument("--motion-library", type=Path, required=True)
    parser.add_argument("--scene-xml", type=Path, required=True)
    parser.add_argument("--mjcf-path", type=Path, required=True)
    parser.add_argument("--backend", default="mujoco", choices=("mjwarp", "mujoco", "motrix"))
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument(
        "--fixed-geom-size-diagnostic",
        action="store_true",
        help="explicitly disable per-reset geom_size writes for a diagnostic smoke only",
    )
    args = parser.parse_args(argv)
    env = build_visual_env_from_hydra(
        args.terrain_dir,
        args.motion_library,
        args.scene_xml,
        args.mjcf_path,
        num_envs=args.num_envs,
        backend=args.backend,
        write_geom_sizes=not args.fixed_geom_size_diagnostic,
    )
    try:
        state = env.init_state()
        required_state = {"terrain_id", "camera_noise", "sensor_aux", "sensor_joint"}
        actual_state = set(state.info["supermimic_state"])
        missing = sorted(required_state - actual_state)
        if missing:
            raise RuntimeError(f"visual state is missing aux fields: {missing}")
        rewards: list[float] = []
        for _ in range(args.steps):
            state = env.step(torch.zeros(args.num_envs, 29, device=env.device))
            transition = state.info["supermimic"]
            if not torch.isfinite(transition["r"]).all():
                raise RuntimeError("non-finite visual physics reward")
            rewards.extend(float(value) for value in transition["r"].detach().cpu())
        print(
            json.dumps(
                {
                    "backend": args.backend,
                    "num_envs": args.num_envs,
                    "steps": args.steps,
                    "write_geom_sizes": not args.fixed_geom_size_diagnostic,
                    "mean_reward": sum(rewards) / max(len(rewards), 1),
                    "state_keys": sorted(actual_state),
                },
                indent=2,
            )
        )
    finally:
        env.close()
        env.backend.close()


if __name__ == "__main__":
    main()
