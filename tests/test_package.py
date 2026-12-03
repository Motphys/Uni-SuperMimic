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
# The library depends on torch, numpy and rich only: no UniLab (its environment protocol is
# structural, so a task on UniLab, on mjlab or on its own simulator needs nothing more), no
# simulator, no task code, and tensorboard only inside the optional sink.
FORBIDDEN_IMPORTS = (
    "unilab",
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


def test_library_needs_only_torch_numpy_and_rich() -> None:
    requires = importlib.metadata.requires("unisupermimic") or []
    names = [re.split(r"[ ;\[(<>!=~]", require)[0] for require in requires]
    base = {
        name for require, name in zip(requires, names, strict=True) if "extra ==" not in require
    }
    extras = {require.split(";")[0].strip() for require in requires if "extra ==" in require}
    # The ROCm dependency profile (pyproject.rocm.toml) adds torch's ROCm triton as two direct
    # requirements; nothing else belongs to the library.
    required = {"numpy", "rich", "torch"}
    assert required <= base <= required | {"triton", "triton-rocm"}, base
    assert extras == {"tensorboard>=2.21.0"}, extras


def test_the_library_runs_without_unilab(tmp_path, monkeypatch) -> None:
    """With every ``import unilab`` failing, a task that provides the protocol itself trains and logs.

    The fake environment is such a task: it implements ``num_envs``, ``init_state``, ``step``,
    ``state`` and ``supermimic_mdp`` on its own. The learner's default switches stay on, so the
    run takes the CUDA-graph paths where there is a CUDA device.
    """
    import torch

    from tests.fakes import FakeEnv, make_config, make_run
    from unisupermimic import SuperMimicLearner, SuperMimicLogger
    from unisupermimic.training.logger import _device_info_line

    monkeypatch.setitem(sys.modules, "unilab", None)
    with pytest.raises(ImportError):
        import unilab  # noqa: F401

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = make_config()
    sink = SuperMimicLogger(env_name="FakeEnv", num_envs=4, log_dir=tmp_path, console=False)
    learner = SuperMimicLearner(FakeEnv(num_envs=4, device=device), config, tmp_path / "run")
    try:
        learner.train(
            run=make_run(iterations=2), sink=sink
        )  # ``train`` finishes and closes the sink
    finally:
        learner.close()
    warmup = max(config.warmup_steps, learner.mdp.history_length, config.wm_window)
    assert learner.sim_steps == 4 * (warmup + 2)  # the warm-up, then one collect step per iteration
    assert _device_info_line().startswith("CPU: ")
