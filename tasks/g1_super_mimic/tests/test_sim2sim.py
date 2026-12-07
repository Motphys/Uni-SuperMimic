"""SuperMimic-owned sim2sim contract tests."""

import json
from pathlib import Path

import pytest
from omegaconf import DictConfig, OmegaConf
from unilab.utils.sim2sim import CrossBackendIncompatibleError

from unisupermimic_g1.sim2sim import (
    extract_contract_snapshot,
    read_contract_snapshot,
    resolve_sim2sim_config,
    restore_contract,
    translate_legacy_fields,
)

LIBRARY = "tasks/g1_super_mimic/src/unisupermimic_g1/assets/motions/g1/lafan1_supermimic/walk1_subject1.csv"


def _cfg() -> DictConfig:
    return OmegaConf.create(
        {
            "algo": {
                "policy_hidden": [2048, 1024, 512, 256],
                "policy_type": "mlp",
                "joint_dim": 192,
                "joint_heads": 4,
                "joint_ff_dim": 512,
                "amp": "bf16",
            },
            "env": {
                "observations": {
                    "policy": {
                        "terms": {
                            "obs": {
                                "func": "unisupermimic_g1.tasks.g1_super_mimic.manager_terms.supermimic_obs"
                            }
                        }
                    }
                },
                "actions": {
                    "joint_pos": {
                        "_target": "unisupermimic_g1.tasks.g1_super_mimic.manager_terms.SuperMimicActionCfg"
                    }
                },
                "commands": {
                    "motion": {
                        "goal_frames": 10,
                        "history_length": 10,
                        "wm_structured": False,
                        "wm_accel": False,
                        "representation": "gencoord",
                        "context_dim": 33,
                        "motion_files": [LIBRARY],
                        "mjcf_path": "tasks/g1_super_mimic/src/unisupermimic_g1/assets/robots/g1/supermimic.xml",
                    }
                },
            },
        }
    )


def _write_snapshot(run_dir: Path, snapshot: dict) -> None:
    (run_dir / "run_config.json").write_text(
        json.dumps({"contract_snapshot": snapshot}), encoding="utf-8"
    )


def test_snapshot_contains_supermimic_policy_and_motion_fields() -> None:
    snapshot = extract_contract_snapshot(_cfg())

    # The goal window, the history length and the codec flag are the command term's
    # settings: the snapshot carries them under ``env.commands.motion``.
    assert snapshot["env.commands.motion.goal_frames"] == 10
    assert snapshot["env.commands.motion.history_length"] == 10
    assert snapshot["env.commands.motion.wm_structured"] is False
    assert snapshot["env.commands.motion.wm_accel"] is False
    assert snapshot["env.commands.motion.representation"] == "gencoord"
    assert snapshot["algo.policy_hidden"] == [2048, 1024, 512, 256]
    assert snapshot["env.commands.motion.context_dim"] == 33
    assert len(snapshot["env.commands.motion.motion_files"]) == 1
    assert not any(
        path in snapshot for path in ("algo.goal_frames", "algo.hist", "algo.wm_structured")
    )


def test_read_snapshot_backfills_codec_fields_from_full_config(tmp_path: Path) -> None:
    config = OmegaConf.to_container(_cfg(), resolve=True)
    (tmp_path / "run_config.json").write_text(
        json.dumps({"config": config, "contract_snapshot": {}}), encoding="utf-8"
    )
    snapshot = read_contract_snapshot(tmp_path)
    assert snapshot["env.commands.motion.wm_accel"] is False
    assert snapshot["env.commands.motion.representation"] == "gencoord"


def test_unilab_to_downstream_relocation_is_strictly_compatible(tmp_path: Path) -> None:
    cfg = _cfg()
    snapshot = extract_contract_snapshot(cfg)
    snapshot["env.commands.motion.motion_files"] = [
        "src/unilab/assets/motions/g1/lafan1_supermimic/walk1_subject1.csv"
    ]
    snapshot["env.commands.motion.mjcf_path"] = "src/unilab/assets/robots/g1/supermimic.xml"
    snapshot = json.loads(
        json.dumps(snapshot).replace(
            "unisupermimic_g1.tasks.g1_super_mimic",
            "unilab.tasks.motion_tracking.g1.supermimic",
        )
    )
    _write_snapshot(tmp_path, snapshot)

    assert resolve_sim2sim_config(tmp_path, cfg, strict=True) is cfg


def test_policy_shape_mismatch_fails_closed(tmp_path: Path) -> None:
    source = _cfg()
    target = _cfg()
    OmegaConf.update(target, "algo.policy_hidden", [512, 256])
    _write_snapshot(tmp_path, extract_contract_snapshot(source))

    with pytest.raises(CrossBackendIncompatibleError, match="algo.policy_hidden"):
        resolve_sim2sim_config(tmp_path, target, strict=True)


def test_structured_world_model_mismatch_fails_closed(tmp_path: Path) -> None:
    source = _cfg()
    OmegaConf.update(source, "env.commands.motion.wm_structured", True)
    target = _cfg()
    _write_snapshot(tmp_path, extract_contract_snapshot(source))

    with pytest.raises(CrossBackendIncompatibleError, match="wm_structured"):
        resolve_sim2sim_config(tmp_path, target, strict=True)


def test_goal_window_of_another_size_is_part_of_the_contract(tmp_path: Path) -> None:
    source = _cfg()
    target = _cfg()
    OmegaConf.update(target, "env.commands.motion.goal_frames", 5)
    _write_snapshot(tmp_path, extract_contract_snapshot(source))

    with pytest.raises(CrossBackendIncompatibleError, match="goal_frames"):
        resolve_sim2sim_config(tmp_path, target, strict=True)


def _legacy_snapshot() -> dict:
    """A snapshot as the pre-library releases wrote it (``main`` before the split).

    The task's terms lived under ``unisupermimic.tasks.motion_tracking.g1.supermimic``
    then; the goal window, the history length and the codec flag were learner
    settings (``algo.*``) kept equal to the command term's by hand, and the assets
    lived under another root.
    """
    snapshot = json.loads(
        json.dumps(extract_contract_snapshot(_cfg())).replace(
            "unisupermimic_g1.tasks.g1_super_mimic",
            "unisupermimic.tasks.motion_tracking.g1.supermimic",
        )
    )
    del snapshot["env.commands.motion.history_length"]
    del snapshot["env.commands.motion.wm_structured"]
    snapshot["algo.hist"] = 10
    snapshot["algo.wm_structured"] = True
    snapshot["algo.goal_frames"] = 10
    snapshot["env.commands.motion.motion_files"] = [
        "/vanished/worktree/src/unisupermimic/assets/motions/g1/lafan1_supermimic/walk1_subject1.csv"
    ]
    snapshot["env.commands.motion.mjcf_path"] = (
        "/vanished/worktree/src/unisupermimic/assets/robots/g1/supermimic.xml"
    )
    return snapshot


def test_legacy_snapshot_keys_are_translated_and_retired_keys_dropped() -> None:
    translated = translate_legacy_fields({**_legacy_snapshot(), "algo.test_hidden_dims": [8, 8]})

    assert translated["env.commands.motion.history_length"] == 10
    assert translated["env.commands.motion.wm_structured"] is True
    assert translated["env.commands.motion.goal_frames"] == 10
    assert not {
        "algo.hist",
        "algo.wm_structured",
        "algo.goal_frames",
        "algo.test_hidden_dims",
    } & set(translated)


def test_legacy_run_evaluates_on_the_current_contract(tmp_path: Path) -> None:
    cfg = _cfg()
    _write_snapshot(tmp_path, _legacy_snapshot())

    # The legacy codec flag becomes the command term's; the library and the robot
    # model are the same assets under the vanished worktree's root.
    restore_contract(cfg, read_contract_snapshot(tmp_path))
    assert cfg.env.commands.motion.wm_structured is True
    assert cfg.env.commands.motion.history_length == 10
    assert cfg.env.commands.motion.motion_files == [LIBRARY]
    assert resolve_sim2sim_config(tmp_path, cfg, strict=True) is cfg


def test_legacy_run_with_another_history_length_fails_closed(tmp_path: Path) -> None:
    cfg = _cfg()
    legacy = _legacy_snapshot()
    legacy["algo.hist"] = 6
    _write_snapshot(tmp_path, legacy)

    with pytest.raises(CrossBackendIncompatibleError, match="history_length"):
        resolve_sim2sim_config(tmp_path, cfg, strict=True)


def test_unknown_snapshot_key_is_rejected(tmp_path: Path) -> None:
    _write_snapshot(tmp_path, {**extract_contract_snapshot(_cfg()), "algo.wm_batc": 8})

    with pytest.raises(CrossBackendIncompatibleError, match="algo.wm_batc"):
        resolve_sim2sim_config(tmp_path, _cfg(), strict=True)


def test_restore_contract_applies_the_task_settings_of_a_run() -> None:
    cfg = _cfg()
    snapshot = extract_contract_snapshot(_cfg())
    snapshot["env.commands.motion.motion_files"] = ["data/library/recorded.pt"]
    snapshot["env.commands.motion.goal_frames"] = 4
    snapshot["env.commands.motion.history_length"] = 6
    snapshot["env.commands.motion.wm_structured"] = True
    snapshot["algo.policy_hidden"] = [512, 256]

    restore_contract(cfg, snapshot)

    assert cfg.env.commands.motion.motion_files == ["data/library/recorded.pt"]
    assert cfg.env.commands.motion.goal_frames == 4
    assert cfg.env.commands.motion.history_length == 6
    assert cfg.env.commands.motion.wm_structured is True
    assert cfg.algo.policy_hidden == [512, 256]


def test_joint_policy_mismatch_fails_closed(tmp_path: Path) -> None:
    source = _cfg()
    OmegaConf.update(source, "algo.policy_type", "joint")
    target = _cfg()
    (tmp_path / "run_config.json").write_text(
        json.dumps({"contract_snapshot": extract_contract_snapshot(source)}),
        encoding="utf-8",
    )

    with pytest.raises(CrossBackendIncompatibleError, match="algo.policy_type"):
        resolve_sim2sim_config(tmp_path, target, strict=True)
