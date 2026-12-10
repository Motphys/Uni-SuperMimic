"""SuperMimic policy-I/O contract snapshots and strict evaluation checks."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf
from unilab.utils.sim2sim import DENYLIST as UPSTREAM_DENYLIST
from unilab.utils.sim2sim import (
    WARNING_LIST,
    CrossBackendIncompatibleError,
    policy_load_dim_guard,
)

from unisupermimic import SuperMimicConfig
from unisupermimic_g1.architectures import architecture_algo_fields, model_spec_from_config

# Fields of this task's contract that must match across backends on top of
# UniLab's: the command term's settings that size the policy I/O and select the
# codec, and every learner setting that changes a network shape (the ``algo.*``
# keys of the task config).
SUPERMIMIC_DENYLIST = [
    *(f"algo.{name}" for name in SuperMimicConfig.shape_fields()),
    "algo.policy_type",
    *(f"algo.{name}" for name in architecture_algo_fields()),
    "model_spec",
    "env.commands.motion.goal_frames",
    "env.commands.motion.history_length",
    "env.commands.motion.wm_structured",
    "env.commands.motion.critic_feature_mode",
    "env.commands.motion.observation_mode",
    "env.commands.motion.context_dim",
    "env.commands.motion.motion_files",
    "env.commands.motion.mjcf_path",
]
DENYLIST = list(dict.fromkeys([*UPSTREAM_DENYLIST, *SUPERMIMIC_DENYLIST]))
SNAPSHOT_FIELDS = [*DENYLIST, *WARNING_LIST]
ENV_STRUCTURAL_DENYLIST = [path for path in DENYLIST if path.startswith("env.")]

# Keys of snapshots written by the earlier releases, mapped to where the value lives
# now (``None``: retired without a replacement). The goal window, the history length
# and the codec flag were learner settings that the training entrypoint kept equal to
# the command term's by hand, and ``algo.test_hidden_dims`` overrode the deployed
# policy's width (``policy_layout`` still reads it from such checkpoints).
LEGACY_FIELDS = {
    "algo.goal_frames": "env.commands.motion.goal_frames",
    "algo.hist": "env.commands.motion.history_length",
    "algo.wm_structured": "env.commands.motion.wm_structured",
    "algo.test_hidden_dims": None,
}
DEFAULT_FIELDS = {
    "env.commands.motion.critic_feature_mode": "goal",
    "env.commands.motion.observation_mode": "proprio",
}

# What an evaluation rebuilds from a run's snapshot: the motion library, the task
# settings the policy was trained against, and the learner settings that size the
# networks (the evaluator does not train, so these only have to match the snapshot).
RESTORE_FIELDS = (
    "env.commands.motion.motion_files",
    "env.commands.motion.goal_frames",
    "env.commands.motion.history_length",
    "env.commands.motion.wm_structured",
    "env.commands.motion.critic_feature_mode",
    "env.commands.motion.observation_mode",
    *(f"algo.{name}" for name in SuperMimicConfig.shape_fields()),
    "algo.policy_type",
    *(f"algo.{name}" for name in architecture_algo_fields()),
    "model_spec",
)


def _unsupported_snapshot(run_dir: Path, reason: str) -> CrossBackendIncompatibleError:
    return CrossBackendIncompatibleError(
        f"Unsupported SuperMimic source run: {reason}\n"
        f"Source run: {run_dir}\n"
        "Expected run_config.json with a canonical contract_snapshot mapping."
    )


def _select(cfg: Any, path: str) -> Any:
    return OmegaConf.select(cfg, path)


def _to_plain(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


def extract_contract_snapshot(full_cfg: DictConfig) -> dict[str, Any]:
    """Describe the task and architecture contracts needed to reproduce an evaluation."""
    cfg: Any = full_cfg if OmegaConf.is_config(full_cfg) else OmegaConf.create(full_cfg)
    snapshot: dict[str, Any] = {}
    for path in SNAPSHOT_FIELDS:
        value = _select(cfg, path)
        if value is not None:
            snapshot[path] = _to_plain(value)
    snapshot["model_spec"] = model_spec_from_config(cfg)
    return snapshot


def translate_legacy_fields(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Map the contract keys of the earlier releases onto the current schema.

    Keys of the current schema keep their value and their order; a legacy key
    fills its new home only when the snapshot does not carry that key as well
    (the goal window existed in both places, equal by the entrypoint's check).
    """
    translated = {path: value for path, value in snapshot.items() if path not in LEGACY_FIELDS}
    for path, value in snapshot.items():
        target = LEGACY_FIELDS.get(path)
        if target is not None:
            translated.setdefault(target, value)
    for path, value in DEFAULT_FIELDS.items():
        translated.setdefault(path, value)
    return translated


def read_contract_snapshot(run_dir: str | Path) -> dict[str, Any]:
    """The run's contract snapshot on the current schema (legacy keys translated)."""
    return translate_legacy_fields(_read_snapshot(Path(run_dir)))


def _asset_identity(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    normalized = value.replace("\\", "/")
    marker = "/assets/"
    if marker in normalized:
        return "assets/" + normalized.split(marker, 1)[1]
    if normalized.startswith("assets/"):
        return normalized
    return normalized


def _same_library(source: Any, current: Any) -> bool:
    """Whether two motion file lists name the same library under possibly different roots."""
    source, current = _to_plain(source), _to_plain(current)
    if not isinstance(source, list) or not isinstance(current, list):
        return False
    return [_asset_identity(item) for item in source] == [_asset_identity(item) for item in current]


def restore_contract(target_cfg: DictConfig, snapshot: Mapping[str, Any]) -> DictConfig:
    """Apply a run's contract to the configuration an evaluation environment is built from.

    The motion library stays the one of ``target_cfg`` when it is the same library
    under another root, so a run evaluates from any checkout that holds its assets.
    """
    contract = translate_legacy_fields(dict(snapshot))
    for path in RESTORE_FIELDS:
        if path not in contract:
            continue
        value = contract[path]
        if path == "env.commands.motion.motion_files" and _same_library(
            value, _select(target_cfg, path)
        ):
            continue
        # An optional actor recipe can declare shape fields absent from the base config.
        OmegaConf.update(target_cfg, path, value, merge=False, force_add=True)
    return target_cfg


TASK_MODULE = "unisupermimic_g1"
# Where the same task's terms lived before: UniLab's own G1 motion-tracking package and
# this repository's layout before the split into the library and the application.
TASK_MODULE_ALIASES = (
    "unilab.tasks.motion_tracking.g1.supermimic",
    "unisupermimic.tasks.motion_tracking.g1.supermimic",
)


def _normalize(value: Any) -> Any:
    """The comparison form of a contract value (module paths unified, numbers as floats)."""
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)
    if isinstance(value, str):
        for alias in TASK_MODULE_ALIASES:
            value = value.replace(alias, TASK_MODULE)
        return value
    if isinstance(value, bool):
        return value
    if isinstance(value, dict):
        return {str(key): _normalize(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    if isinstance(value, (int, float)):
        return float(value)
    return value


def _normalize_contract_value(path: str, value: Any) -> Any:
    normalized = _normalize(value)
    if path == "env.commands.motion.mjcf_path":
        return _asset_identity(normalized)
    if path == "env.commands.motion.motion_files" and isinstance(normalized, list):
        return [_asset_identity(item) for item in normalized]
    return normalized


def _format_value(value: Any) -> str:
    return json.dumps(_normalize(value), ensure_ascii=False, sort_keys=True)


def _diff_line(path: str, source_value: Any, target_value: Any) -> str:
    return f"{path}: source={_format_value(source_value)} target={_format_value(target_value)}"


def _asymmetric_line(path: str, value: Any, *, source_present: bool) -> str:
    if source_present:
        return (
            f"{path}: source={_format_value(value)} target=<absent>; "
            "set the target field explicitly"
        )
    return (
        f"{path}: source=<absent> target={_format_value(value)}; "
        "set the source field explicitly in a supported run"
    )


def _read_snapshot(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "run_config.json"
    if not path.is_file():
        raise _unsupported_snapshot(run_dir, f"{path} does not exist.")
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _unsupported_snapshot(run_dir, f"{path} is not valid JSON ({exc}).") from exc
    if not isinstance(parsed, dict):
        raise _unsupported_snapshot(run_dir, f"{path} top level is not a JSON object.")
    snapshot = parsed.get("contract_snapshot")
    if not isinstance(snapshot, dict):
        raise _unsupported_snapshot(run_dir, "contract_snapshot is missing or is not a mapping.")
    return snapshot


def resolve_sim2sim_config(
    source_run_dir: str | Path | None,
    target_cfg: DictConfig,
    *,
    algo_name: str | None = None,
    strict: bool = True,
) -> DictConfig | None:
    del algo_name
    if source_run_dir is None:
        return None
    run_dir = Path(source_run_dir)
    snapshot = translate_legacy_fields(_read_snapshot(run_dir))
    unknown_paths = sorted(set(snapshot) - set(SNAPSHOT_FIELDS))
    if unknown_paths:
        raise _unsupported_snapshot(
            run_dir,
            "contract_snapshot contains keys outside the SuperMimic schema: "
            + ", ".join(unknown_paths),
        )

    denials: list[str] = []
    for path, source_value in snapshot.items():
        target_value = _select(target_cfg, path)
        if target_value is None:
            if path in ENV_STRUCTURAL_DENYLIST:
                denials.append(_asymmetric_line(path, source_value, source_present=True))
            continue
        if _normalize_contract_value(path, source_value) == _normalize_contract_value(
            path, target_value
        ):
            continue
        line = _diff_line(path, source_value, target_value)
        if path in DENYLIST:
            denials.append(line)
        else:
            print(f"[sim2sim] WARNING override {line}")

    for path in ENV_STRUCTURAL_DENYLIST:
        if path not in snapshot:
            target_value = _select(target_cfg, path)
            if target_value is not None:
                denials.append(_asymmetric_line(path, target_value, source_present=False))

    if denials:
        message = f"SuperMimic sim2sim contract mismatch.\nSource run: {run_dir}\n  " + "\n  ".join(
            denials
        )
        if strict:
            raise CrossBackendIncompatibleError(message)
        print(f"[sim2sim] WARNING (non-strict) {message}")
    return target_cfg


__all__ = [
    "DEFAULT_FIELDS",
    "DENYLIST",
    "ENV_STRUCTURAL_DENYLIST",
    "LEGACY_FIELDS",
    "RESTORE_FIELDS",
    "SNAPSHOT_FIELDS",
    "SUPERMIMIC_DENYLIST",
    "extract_contract_snapshot",
    "policy_load_dim_guard",
    "read_contract_snapshot",
    "resolve_sim2sim_config",
    "restore_contract",
    "translate_legacy_fields",
]
