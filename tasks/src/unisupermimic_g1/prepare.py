"""Prepare the shared G1 assets and selected SuperMimic datasets."""

from __future__ import annotations

import argparse
import hashlib
import importlib.resources
import importlib.util
import os
import pickle
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from .asset_paths import (
    DEFAULT_PARKOUR_MODEL,
    DEFAULT_PARKOUR_SCENE,
    DEFAULT_SCENE,
    G1_MODEL_DIR,
    missing_mjcf_mesh_files,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = REPO_ROOT / "data"
VISUAL_ARCHIVES = {
    "php5": {
        "archive": "php_g1_npz_split.tar.gz",
        "drive_id": "19YmOzCZQ6fQh0ur6YJIdO3pzswO4Sc2Y",
        "size": 42_417_827,
        "sha256": "1290bfd348ee44b45583a41389081f2e6526b3299ee09771e511a8efddc59b14",
        "member": "php_g1_npz_split",
        "train": 266,
        "test": 30,
        "terrain_dir": "php_g1_npz_split",
        "train_library": "php_g1_train.pt",
        "test_library": "php_g1_test.pt",
    },
    "parkour16": {
        "archive": "php_stage6_split.tar.gz",
        "drive_id": "1DFBm5taXcQyBn6R5_Ge33l2pRFoOOAGX",
        "size": 293_734_586,
        "sha256": "bc1a738c4a164187038f400fea892141968278c6a118b98b5b646b41d11d311a",
        "member": "php_stage6_split",
        "train": 1322,
        "test": 296,
        "terrain_dir": "php_stage6_split",
        "train_library": "parkour16_g1_train.pt",
        "test_library": "parkour16_g1_test.pt",
    },
}


def _load_robot_preparer():
    script = REPO_ROOT / "tools" / "prepare_supermimic_assets.py"
    spec = importlib.util.spec_from_file_location("_prepare_supermimic_assets", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load robot asset preparer: {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ensure_directory(path: Path) -> None:
    if (path.exists() or path.is_symlink()) and not path.is_dir():
        raise NotADirectoryError(
            f"G1 preparation path exists but is not a directory: {path}; "
            "move or remove that conflicting file, then rerun unisupermimic-prepare"
        )
    try:
        path.mkdir(parents=True, exist_ok=True)
    except FileExistsError as error:
        if not path.is_dir():
            raise NotADirectoryError(
                f"G1 preparation path exists but is not a directory: {path}; "
                "move or remove that conflicting file, then rerun unisupermimic-prepare"
            ) from error
        raise


def prepare_visual_robot_assets() -> tuple[Path, Path]:
    """Materialize portable visual MJCF files using the shared packaged meshes."""
    import mujoco

    from .visual.assets import prepare_parkour_g1_asset, prepare_parkour_scene
    from .visual.terrain.unilab import materialize_scene_xml

    if not (DEFAULT_PARKOUR_MODEL.is_file() and DEFAULT_PARKOUR_SCENE.is_file()):
        with importlib.resources.as_file(
            importlib.resources.files("unilab.assets.robots.g1").joinpath("g1_sphere_hand.xml")
        ) as source:
            prepare_parkour_g1_asset(
                source,
                DEFAULT_PARKOUR_MODEL,
                mesh_dir=G1_MODEL_DIR / "assets",
                meshdir="assets",
                overwrite=True,
            )
        bare_scene = G1_MODEL_DIR / ".scene_parkour_g1_base.xml"
        try:
            prepare_parkour_scene(
                DEFAULT_SCENE,
                DEFAULT_PARKOUR_MODEL,
                bare_scene,
                overwrite=True,
            )
            materialize_scene_xml(bare_scene, DEFAULT_PARKOUR_SCENE, overwrite=True)
        finally:
            bare_scene.unlink(missing_ok=True)

    missing_meshes = missing_mjcf_mesh_files(DEFAULT_PARKOUR_MODEL)
    if missing_meshes:
        raise FileNotFoundError(
            "visual G1 MJCF is missing mesh files: "
            + ", ".join(str(path) for path in missing_meshes)
        )

    model = mujoco.MjModel.from_xml_path(str(DEFAULT_PARKOUR_SCENE))
    for slot in range(16):
        name = f"parkour_box_{slot:02d}"
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if body_id < 0 or model.body_mocapid[body_id] < 0 or geom_id < 0:
            raise ValueError(f"visual scene has no mocap obstacle slot {name}")
        if model.geom_contype[geom_id] != 2 or model.geom_conaffinity[geom_id] != 0:
            raise ValueError(f"visual obstacle slot {name} has invalid collision settings")
    return DEFAULT_PARKOUR_MODEL, DEFAULT_PARKOUR_SCENE


def prepare_robot_assets(*, include_lafan1: bool = False) -> None:
    module = _load_robot_preparer()
    _ensure_directory(module.MESH_DIR)
    _ensure_directory(module.URDF_PATH.parent)
    if include_lafan1:
        _ensure_directory(module.MOTION_DIR)
    expected_meshes = (
        module.required_mesh_names(module.URDF_PATH) if module.URDF_PATH.is_file() else []
    )
    assets_ready = bool(expected_meshes) and all(
        (module.MESH_DIR / name).is_file() for name in expected_meshes
    )
    motions_ready = (
        not include_lafan1 or len(tuple(module.MOTION_DIR.glob("*.csv"))) == module.EXPECTED_CLIPS
    )
    if not assets_ready or not motions_ready:
        module.download_assets(include_motions=include_lafan1)
    if not module.ROBOT_XML.is_file():
        module.generate_robot_xml()
    module.validate_robot()
    module.validate_scene()
    if include_lafan1:
        module.validate_motions()
    prepare_visual_robot_assets()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_archive(path: Path, manifest: dict[str, Any]) -> None:
    if path.stat().st_size != manifest["size"]:
        raise ValueError(f"{path}: expected {manifest['size']} bytes, found {path.stat().st_size}")
    digest = _sha256(path)
    if digest != manifest["sha256"]:
        raise ValueError(f"{path}: SHA-256 mismatch: {digest}")


def _download_archive(dataset_dir: Path, manifest: dict[str, Any]) -> Path:
    import gdown

    archive = dataset_dir / manifest["archive"]
    dataset_dir.mkdir(parents=True, exist_ok=True)
    if archive.is_file():
        try:
            _verify_archive(archive, manifest)
            return archive
        except ValueError:
            archive.unlink()
    partial = archive.with_suffix(archive.suffix + ".part")
    if partial.exists() and partial.stat().st_size > manifest["size"]:
        partial.unlink()
    result = gdown.download(id=manifest["drive_id"], output=str(partial), quiet=False, resume=True)
    if result is None or not partial.is_file():
        raise RuntimeError(f"download failed for {manifest['archive']}")
    try:
        _verify_archive(partial, manifest)
    except ValueError:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, archive)
    return archive


def _extract_archive(archive: Path, target_root: Path, member_name: str) -> Path:
    destination = target_root / "raw" / member_name
    if destination.is_dir():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".extract-", dir=destination.parent) as temp_dir:
        temp_root = Path(temp_dir)
        with tarfile.open(archive, "r:gz") as bundle:
            members = bundle.getmembers()
            selected = []
            for item in members:
                path = PurePosixPath(item.name)
                parts = tuple(part for part in path.parts if part not in ("", "."))
                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or not parts
                    or parts[0] != member_name
                    or not (item.isfile() or item.isdir())
                ):
                    raise ValueError(f"unsafe or unexpected archive member: {item.name}")
                selected.append(item)
            if hasattr(tarfile, "data_filter"):
                bundle.extractall(temp_root, members=selected, filter="data")
            else:
                bundle.extractall(temp_root, members=selected)
        extracted = temp_root / member_name
        if not extracted.is_dir():
            raise ValueError(f"archive has no top-level {member_name!r} directory")
        os.replace(extracted, destination)
    return destination


def _prepare_php_dataset(name: str, data_root: Path) -> None:
    from .visual.data.pack import pack_motion_library
    from .visual.data.php import convert_directory
    from .visual.data.validate import validate_split

    prepare_robot_assets()
    manifest = VISUAL_ARCHIVES[name]
    dataset_dir = data_root / name
    archive = _download_archive(dataset_dir, manifest)
    raw = _extract_archive(archive, dataset_dir, manifest["member"])
    output_root = dataset_dir / manifest["terrain_dir"]
    for split in ("train", "test"):
        source = raw / split
        paired_motions = sorted(source.glob("*_motion.npz")) if source.is_dir() else []
        preconverted_clips = sorted(source.glob("*.npz")) if source.is_dir() else []
        if not source.is_dir() or not (paired_motions or preconverted_clips):
            raise ValueError(f"official {name} archive has no NPZ clips in {source}")
        output = output_root / split
        expected = manifest[split]
        try:
            validate_split(output, expected_clips=expected, expected_variants=10)
        except (FileNotFoundError, ValueError):
            output.mkdir(parents=True, exist_ok=True)
            for stale_clip in output.glob("*.npz"):
                stale_clip.unlink()
            if paired_motions:
                convert_directory(str(source), str(output), name, overwrite=True)
            else:
                validate_split(source, expected_clips=expected, expected_variants=10)
                for clip in preconverted_clips:
                    shutil.copy2(clip, output / clip.name)
            validate_split(output, expected_clips=expected, expected_variants=10)
        library_name = manifest[f"{split}_library"]
        library = dataset_dir / library_name
        expected_names = [clip.stem for clip in sorted(output.glob("*.npz"))]
        if not _packed_library_is_valid(library, expected_names):
            pack_motion_library(str(output), str(library), expected_clips=expected)
    print(f"Prepared {name} under {dataset_dir}")


def _packed_library_is_valid(path: Path, expected_names: list[str]) -> bool:
    import torch

    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError):
        return False
    if not isinstance(payload, dict):
        return False
    names, starts, lengths, ref = (
        payload.get("names"),
        payload.get("starts"),
        payload.get("lengths"),
        payload.get("ref"),
    )
    return (
        isinstance(names, list)
        and names == expected_names
        and isinstance(starts, list)
        and len(starts) == len(expected_names)
        and isinstance(lengths, list)
        and len(lengths) == len(expected_names)
        and isinstance(ref, torch.Tensor)
        and ref.ndim == 2
        and ref.shape[1] == 71
        and ref.dtype == torch.float16
        and bool(torch.isfinite(ref).all())
        and all(isinstance(length, int) and length > 0 for length in lengths)
        and starts == [sum(lengths[:index]) for index in range(len(lengths))]
        and ref.shape[0] == sum(lengths)
    )


def _prepare_lafan1() -> None:
    prepare_robot_assets(include_lafan1=True)


def _prepare_boneseed(workers: int, data_root: Path) -> None:
    from .asset_paths import DEFAULT_MODEL
    from .data.boneseed import main as boneseed_main

    boneseed_main(
        [
            "all",
            "--workers",
            str(workers),
            "--input-dir",
            str(data_root / "raw" / "bones_seed"),
            "--output-dir",
            str(data_root / "npz" / "bones_seed"),
            "--library",
            str(data_root / "library" / "bones_seed_compact.pt"),
            "--cache-dir",
            str(data_root / ".cache" / "bones_seed"),
            "--model",
            str(DEFAULT_MODEL),
        ]
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("robot", help="prepare shared and visual G1 robot assets")
    dataset = subparsers.add_parser("dataset", help="prepare one motion or parkour dataset")
    dataset.add_argument("name", choices=("lafan1", "bones-seed", "php5", "parkour16"))
    dataset.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    dataset.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)
    if args.command == "robot":
        prepare_robot_assets()
    elif args.name == "lafan1":
        _prepare_lafan1()
    elif args.name == "bones-seed":
        prepare_robot_assets()
        _prepare_boneseed(args.workers, args.data_root.expanduser().resolve())
    else:
        prepare_robot_assets()
        root = args.data_root.expanduser().resolve()
        _prepare_php_dataset(args.name, root)


if __name__ == "__main__":
    main()
