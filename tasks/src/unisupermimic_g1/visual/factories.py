"""RayCamera environment factories with configurable environment counts."""

from __future__ import annotations

from pathlib import Path

from unisupermimic_g1.asset_paths import G1_MODEL_DIR

from .unilab_env import build_visual_env_from_hydra


def _build(
    terrain_dir: Path,
    motion_library: Path,
    *,
    num_envs: int,
    eval_mode: bool,
    asset_root: str | Path | None = None,
    backend: str = "mjwarp",
):
    assets = (
        G1_MODEL_DIR
        if asset_root is None
        else Path(asset_root).expanduser().resolve() / "parkour_g1"
    )
    return build_visual_env_from_hydra(
        terrain_dir,
        motion_library,
        assets / "scene_parkour_g1_boxes.xml",
        assets / "parkour_g1.xml",
        num_envs=num_envs,
        backend=backend,
        write_geom_sizes=True,
        ray_camera=True,
        eval_mode=eval_mode,
    )


def build_php5_ray_env(
    *,
    num_envs: int = 4096,
    data_root: str | Path,
    asset_root: str | Path | None = None,
    backend: str = "mjwarp",
):
    data = Path(data_root).expanduser().resolve() / "php5"
    return _build(
        data / "php_g1_npz_split" / "train",
        data / "php_g1_train.pt",
        num_envs=num_envs,
        eval_mode=False,
        asset_root=asset_root,
        backend=backend,
    )


def build_php5_ray_eval_env(
    *,
    num_envs: int = 30,
    data_root: str | Path,
    asset_root: str | Path | None = None,
    backend: str = "mjwarp",
):
    data = Path(data_root).expanduser().resolve() / "php5"
    return _build(
        data / "php_g1_npz_split" / "test",
        data / "php_g1_test.pt",
        num_envs=num_envs,
        eval_mode=True,
        asset_root=asset_root,
        backend=backend,
    )


def build_parkour16_ray_env(
    *,
    num_envs: int = 4096,
    data_root: str | Path,
    asset_root: str | Path | None = None,
    backend: str = "mjwarp",
):
    data = Path(data_root).expanduser().resolve() / "parkour16"
    return _build(
        data / "php_stage6_split" / "train",
        data / "parkour16_g1_train.pt",
        num_envs=num_envs,
        eval_mode=False,
        asset_root=asset_root,
        backend=backend,
    )


def build_parkour16_ray_eval_env(
    *,
    num_envs: int = 296,
    data_root: str | Path,
    asset_root: str | Path | None = None,
    backend: str = "mjwarp",
):
    data = Path(data_root).expanduser().resolve() / "parkour16"
    return _build(
        data / "php_stage6_split" / "test",
        data / "parkour16_g1_test.pt",
        num_envs=num_envs,
        eval_mode=True,
        asset_root=asset_root,
        backend=backend,
    )
