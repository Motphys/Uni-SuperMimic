#!/usr/bin/env python3
"""Verify the core and G1 wheels and source distributions."""

from __future__ import annotations

import argparse
import zipfile
from email.parser import Parser
from pathlib import Path

CORE_REQUIRED = {
    "unisupermimic/py.typed",
    "unisupermimic/contracts/schema.py",
    "unisupermimic/models/__init__.py",
    "unisupermimic/training/learner.py",
}
G1_REQUIRED = {
    "unisupermimic_g1/asset_paths.py",
    "unisupermimic_g1/assets/robots/g1/scene_supermimic.xml",
    "unisupermimic_g1/assets/robots/g1/scene_supervisualmimic.xml",
    "unisupermimic_g1/assets/robots/g1/supermimic.xml",
    "unisupermimic_g1/assets/robots/g1/supervisualmimic.xml",
    "unisupermimic_g1/conf/supermimic/config.yaml",
    "unisupermimic_g1/conf/supermimic/joint_attention.yaml",
    "unisupermimic_g1/conf/supermimic/visual_parkour.yaml",
    "unisupermimic_g1/conf/supermimic/visual_php.yaml",
    "unisupermimic_g1/conf/supermimic/task/g1_super_visual_mimic/base.yaml",
    "unisupermimic_g1/conf/supermimic/task/g1_super_visual_mimic/mjwarp.yaml",
    "unisupermimic_g1/conf/supermimic/task/g1_super_mimic/base.yaml",
    "unisupermimic_g1/conf/supermimic/task/g1_super_mimic/mjwarp.yaml",
    "unisupermimic_g1/conf/supermimic/task/g1_super_mimic/motrix.yaml",
    "unisupermimic_g1/conf/supermimic/task/g1_super_mimic/mujoco.yaml",
    "unisupermimic_g1/data/boneseed.py",
    "unisupermimic_g1/env.py",
    "unisupermimic_g1/evaluate.py",
    "unisupermimic_g1/registry.py",
    "unisupermimic_g1/scripts/train_supermimic.py",
    "unisupermimic_g1/visual/mdp.py",
    "unisupermimic_g1/visual/depth.py",
    "unisupermimic_g1/visual/evaluate.py",
}
G1_ENTRY_POINTS = {
    "unisupermimic-boneseed",
    "unisupermimic-eval",
    "unisupermimic-train",
    "unisupermimic-video",
    "unisupermimic-visual-eval",
}


def _artifact(dist: Path, pattern: str) -> Path:
    matches = list(dist.glob(pattern))
    if len(matches) != 1:
        raise AssertionError(f"expected one dist/{pattern}, found {matches}")
    return matches[0]


def _check_core(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    missing = sorted(CORE_REQUIRED - names)
    assert not missing, f"library modules missing from {wheel}: {missing}"
    stray = sorted(
        name
        for name in names
        if "unisupermimic_g1" in name or "/tasks/" in name or "/conf/" in name
    )
    assert not stray, f"application files in the library wheel {wheel}: {stray}"


def _check_g1(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        missing = sorted(G1_REQUIRED - names)
        assert not missing, f"application files missing from {wheel}: {missing}"
        nested_tasks = sorted(name for name in names if name.startswith("unisupermimic_g1/tasks/"))
        assert not nested_tasks, f"redundant task package in the G1 wheel: {nested_tasks}"
        external_assets = sorted(
            name
            for name in names
            if name.startswith("unisupermimic_g1/assets/motions/")
            or name.startswith("unisupermimic_g1/assets/robots/g1/assets/")
        )
        assert not external_assets, f"downloaded assets in the G1 wheel: {external_assets}"
        metadata_paths = sorted(name for name in names if name.endswith(".dist-info/METADATA"))
        entry_point_paths = sorted(
            name for name in names if name.endswith(".dist-info/entry_points.txt")
        )
        assert len(metadata_paths) == len(entry_point_paths) == 1
        metadata = Parser().parsestr(archive.read(metadata_paths[0]).decode())
        entry_points = archive.read(entry_point_paths[0]).decode()

    extras = set(metadata.get_all("Provides-Extra", []))
    assert "mjwarp" in extras, f"mjwarp extra missing from {wheel}"
    requirements = metadata.get_all("Requires-Dist", [])
    assert any(
        "unilab[mjwarp" in requirement and "extra == 'mjwarp'" in requirement
        for requirement in requirements
    ), f"mjwarp dependency missing from {wheel}"
    missing_entry_points = sorted(
        name for name in G1_ENTRY_POINTS if f"{name} =" not in entry_points
    )
    assert not missing_entry_points, f"console entry points missing: {missing_entry_points}"


def check_distributions(dist: Path) -> None:
    """Check both workspace packages and their publishable metadata."""
    for package in ("unisupermimic", "unisupermimic_g1"):
        _artifact(dist, f"{package}-*.tar.gz")
    core = _artifact(dist, "unisupermimic-*.whl")
    g1 = _artifact(dist, "unisupermimic_g1-*.whl")
    _check_core(core)
    _check_g1(g1)
    print(f"distribution payload ok: {core.name}, {g1.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path, nargs="?", default=Path("dist"))
    args = parser.parse_args()
    check_distributions(args.dist)


if __name__ == "__main__":
    main()
