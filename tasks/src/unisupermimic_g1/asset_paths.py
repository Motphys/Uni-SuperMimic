"""Locate the G1 models shipped inside the application package."""

import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
G1_MODEL_DIR = PACKAGE_ROOT / "assets" / "robots" / "g1"
DEFAULT_SCENE = G1_MODEL_DIR / "scene_supermimic.xml"
DEFAULT_MODEL = G1_MODEL_DIR / "supermimic.xml"
DEFAULT_PARKOUR_SCENE = G1_MODEL_DIR / "scene_parkour_g1_boxes.xml"
DEFAULT_PARKOUR_MODEL = G1_MODEL_DIR / "parkour_g1.xml"
_REPOSITORY_MODEL_ROOT = "tasks/src/unisupermimic_g1/assets/robots/g1"


def _resolve_default(value: str, packaged: Path) -> str:
    normalized = value.replace("\\", "/")
    repository_path = f"{_REPOSITORY_MODEL_ROOT}/{packaged.name}"
    if normalized == repository_path or normalized.endswith(f"/{repository_path}"):
        return str(packaged)
    return value


def resolve_scene_path(value: str) -> str:
    """Resolve the default scene from a checkout to its installed package copy."""
    return _resolve_default(value, DEFAULT_SCENE)


def resolve_mjcf_path(value: str) -> str:
    """Resolve the default robot model from a checkout to its installed package copy."""
    return _resolve_default(value, DEFAULT_MODEL)


def resolve_visual_scene_path(value: str) -> str:
    """Resolve the packaged visual scene when a config carries its checkout path."""
    return _resolve_default(value, DEFAULT_PARKOUR_SCENE)


def resolve_visual_mjcf_path(value: str) -> str:
    """Resolve the packaged visual robot when a config carries its checkout path."""
    return _resolve_default(value, DEFAULT_PARKOUR_MODEL)


def missing_mjcf_mesh_files(value: str | Path) -> tuple[Path, ...]:
    """Return mesh files referenced by an MJCF that do not exist on disk."""
    model_path = Path(value).expanduser().resolve()
    root = ET.parse(model_path).getroot()
    compiler = root.find("compiler")
    mesh_dir = Path(compiler.get("meshdir", ".")) if compiler is not None else Path(".")
    if not mesh_dir.is_absolute():
        mesh_dir = model_path.parent / mesh_dir
    return tuple(
        mesh_dir / mesh.get("file", "")
        for mesh in root.findall("./asset/mesh")
        if not (mesh_dir / mesh.get("file", "")).is_file()
    )
