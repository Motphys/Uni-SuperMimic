"""The published package: lazy imports, light import closure and clean layering."""

from __future__ import annotations

import ast
import importlib.metadata
import re
import subprocess
import sys
from pathlib import Path

import pytest

import unisupermimic

PACKAGE = Path(unisupermimic.__file__).resolve().parent
# The library depends on UniLab's env contract and torch only: no simulator, no
# Manager-Based runtime, no task code, and tensorboard only inside the optional sink.
FORBIDDEN_IMPORTS = (
    "unilab.envs",
    "unilab.managers",
    "unilab.tasks",
    "unilab.training",
    "unilab.scripts",
    "unilab.base.backend",
    "unilab.rl",
    "unisim",
    "mujoco",
    "warp",
    "hydra",
    "omegaconf",
    "unisupermimic_g1",
)
# The library's sub-packages, bottom first: a layer imports only from the layers before it.
LAYERS = ("contracts", "models", "training")


def _imports(path: Path) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
    return modules


def test_version_matches_the_distribution_metadata() -> None:
    assert unisupermimic.__version__ == importlib.metadata.version("unisupermimic")
    assert (PACKAGE / "py.typed").is_file()
    assert (PACKAGE / "__init__.py").is_file()


def test_importing_the_package_stays_light() -> None:
    """``import unisupermimic`` must not pull in torch, UniLab's runtime or tensorboard."""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys\n"
            "import unisupermimic\n"
            "heavy = [m for m in sys.modules if m.split('.')[0] in "
            "('torch', 'tensordict', 'tensorboard', 'rich', 'hydra', 'unisim', 'mujoco')]\n"
            "assert not heavy, f'unisupermimic pulled in heavy modules: {heavy}'\n",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_every_public_name_resolves_and_unknown_names_fail() -> None:
    for name in unisupermimic.__all__:
        if name == "__version__":
            continue
        assert getattr(unisupermimic, name) is not None
    assert unisupermimic.SuperMimicLearner.__module__ == "unisupermimic.training.learner"
    with pytest.raises(AttributeError, match="has no attribute 'NotAThing'"):
        unisupermimic.NotAThing  # noqa: B018
    assert sorted(unisupermimic.__all__) == dir(unisupermimic)


def test_sub_packages_depend_downwards_only() -> None:
    """The layers are ``contracts`` <- ``models`` <- ``training``: a layer imports only below it."""
    violations = []
    for path in sorted(PACKAGE.rglob("*.py")):
        parts = path.relative_to(PACKAGE).with_suffix("").parts
        if len(parts) < 2:
            continue  # the facade, the configuration and the inference module sit above the layers
        layer = parts[0]
        for module in _imports(path):
            if not module.startswith("unisupermimic."):
                continue
            target = module.split(".")[1]
            if target in LAYERS and LAYERS.index(target) > LAYERS.index(layer):
                violations.append(("/".join(parts), module))
    assert violations == [], f"a layer imports from above it: {violations}"


def test_library_modules_do_not_import_the_runtime_or_task_code() -> None:
    violations = []
    for path in sorted(PACKAGE.rglob("*.py")):
        for module in _imports(path):
            root = module.split(".")[0]
            if module.startswith(FORBIDDEN_IMPORTS) or root in FORBIDDEN_IMPORTS:
                violations.append((path.name, module))
            if module.startswith("tensorboard") and path.name != "logger.py":
                violations.append((path.name, module))
    assert violations == [], f"the library imports beyond its contract: {violations}"


def test_library_needs_only_unilab_torch_and_rich() -> None:
    requires = importlib.metadata.requires("unisupermimic") or []
    names = [re.split(r"[ ;\[(<>!=~]", require)[0] for require in requires]
    base = {
        name for require, name in zip(requires, names, strict=True) if "extra ==" not in require
    }
    extras = {require.split(";")[0].strip() for require in requires if "extra ==" in require}
    # The ROCm dependency profile (pyproject.rocm.toml) adds torch's ROCm triton as two direct
    # requirements; nothing else belongs to the library.
    required = {"unilab", "rich", "torch"}
    assert required <= base <= required | {"triton", "triton-rocm"}, base
    assert extras == {"tensorboard>=2.21.0"}, extras
