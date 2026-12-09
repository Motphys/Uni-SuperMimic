"""Locate the G1 models shipped inside the application package."""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
G1_MODEL_DIR = PACKAGE_ROOT / "assets" / "robots" / "g1"
DEFAULT_SCENE = G1_MODEL_DIR / "scene_supermimic.xml"
DEFAULT_MODEL = G1_MODEL_DIR / "supermimic.xml"
_REPOSITORY_MODEL_ROOTS = (
    "tasks/g1_super_mimic/src/unisupermimic_g1/assets/robots/g1",
    "src/unisupermimic/assets/robots/g1",
    "src/unilab/assets/robots/g1",
)


def _resolve_default(value: str, packaged: Path) -> str:
    normalized = value.replace("\\", "/")
    for root in _REPOSITORY_MODEL_ROOTS:
        repository_path = f"{root}/{packaged.name}"
        if normalized == repository_path or normalized.endswith(f"/{repository_path}"):
            return str(packaged)
    return value


def resolve_scene_path(value: str) -> str:
    """Resolve the default scene from a checkout to its installed package copy."""
    return _resolve_default(value, DEFAULT_SCENE)


def resolve_mjcf_path(value: str) -> str:
    """Resolve the default robot model from a checkout to its installed package copy."""
    return _resolve_default(value, DEFAULT_MODEL)
