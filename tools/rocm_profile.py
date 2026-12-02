"""Regenerate pyproject.rocm.toml from pyproject.toml.

The ROCm profile is the default project with the ROCm torch build and without
the CUDA-only mjwarp backend; generating it keeps the two profiles from drifting
apart. Run through ``make rocm-profile`` after changing pyproject.toml.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = """# ROCm dependency profile: the default pyproject.toml with the ROCm torch build and
# without the CUDA-only mjwarp backend (mjwarp pulls warp-lang, which has no ROCm
# build). Activate with `make sync-rocm`; regenerate uv.rocm.lock with `make lock-rocm`.
# Do not edit by hand: `make rocm-profile` regenerates it from pyproject.toml.
"""

APP_GROUP = re.compile(r'^app = \["unisupermimic-g1\[(?P<extras>[^\]]*)\]"\]$', re.M)
PROJECT_TABLE = re.compile(r"^\[project\]\n(?P<body>.*?)(?=^\[)", re.M | re.S)
DEPENDENCIES = re.compile(r"^dependencies = \[\n(?P<items>.*?)^\]\n", re.M | re.S)
TORCH_REQUIREMENT = re.compile(r'^[ \t]*"torch(?=[>=<~!\[])[^\n]*\n', re.M)
UV_SOURCES = re.compile(r"^\[tool\.uv\.sources\]\n", re.M)

ROCM_DEPENDENCIES = """    # torch and its ROCm triton are direct requirements here (not only via
    # unilab) because uv applies tool.uv.sources to direct dependencies only.
    # triton-rocm supplies the AMD backend; triton supplies the Python core.
    "torch>=2.9,<2.15",
    "triton==3.8.0 ; sys_platform == 'linux' and platform_machine == 'x86_64'",
    "triton-rocm==3.8.0 ; sys_platform == 'linux' and platform_machine == 'x86_64'",
"""

ROCM_SOURCES = """[[tool.uv.index]]
name = "pytorch-rocm72"
url = "https://download.pytorch.org/whl/rocm7.2"
explicit = true

[tool.uv.sources]
torch = [
    { index = "pytorch-rocm72", marker = "sys_platform == 'linux' and platform_machine == 'x86_64'" },
]
triton-rocm = [
    { index = "pytorch-rocm72", marker = "sys_platform == 'linux' and platform_machine == 'x86_64'" },
]
"""


def _one(pattern: re.Pattern[str], text: str, what: str) -> re.Match[str]:
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise SystemExit(f"pyproject.toml must contain exactly one {what}; found {len(matches)}")
    return matches[0]


def main() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

    app = _one(APP_GROUP, text, "`app` dependency group")
    text = text[: app.start()] + 'app = ["unisupermimic-g1"]' + text[app.end() :]

    # The dependency list of the [project] table, with torch's requirement replaced by
    # the ROCm build and its triton; every other requirement stays as written.
    project = _one(PROJECT_TABLE, text, "[project] table")
    dependencies = _one(DEPENDENCIES, project.group("body"), "project dependency list")
    items, replaced = TORCH_REQUIREMENT.subn("", dependencies.group("items"))
    if replaced != 1:
        raise SystemExit(f"pyproject.toml must list torch once as a dependency; found {replaced}")
    new_block = "dependencies = [\n" + items + ROCM_DEPENDENCIES + "]\n"
    body = project.group("body")
    body = body[: dependencies.start()] + new_block + body[dependencies.end() :]
    text = text[: project.start("body")] + body + text[project.end("body") :]

    sources = _one(UV_SOURCES, text, "[tool.uv.sources] table")
    text = text[: sources.start()] + ROCM_SOURCES + text[sources.end() :]

    (ROOT / "pyproject.rocm.toml").write_text(HEADER + text, encoding="utf-8")
    print("wrote pyproject.rocm.toml")


if __name__ == "__main__":
    main()
