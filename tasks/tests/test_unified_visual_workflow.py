from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from unisupermimic import SuperMimicConfig
from unisupermimic_g1.architectures import (
    actor_factory_for_spec,
    is_visual_checkpoint,
    model_spec_from_checkpoint,
    model_spec_from_config,
)
from unisupermimic_g1.asset_paths import (
    DEFAULT_PARKOUR_MODEL,
    DEFAULT_PARKOUR_SCENE,
    G1_MODEL_DIR,
    missing_mjcf_mesh_files,
    resolve_visual_mjcf_path,
    resolve_visual_scene_path,
)
from unisupermimic_g1.evaluate import _make_visual_eval_env
from unisupermimic_g1.prepare import _extract_archive, _prepare_php_dataset, _verify_archive
from unisupermimic_g1.scripts.train_supermimic import build_env_override, build_learner_config
from unisupermimic_g1.visual.models.visual_policy import MultiEncoderAE
from unisupermimic_g1.visual.unilab_env import register_visual_env_task

CONFIG_DIR = Path(__file__).parents[1] / "src/unisupermimic_g1/conf/supermimic"


def _compose_task(name: str):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR.resolve())):
        return compose(config_name="config", overrides=[f"task=g1_super_mimic/{name}"])


def test_shared_trainer_loads_visual_and_tracking_task_specs():
    from unilab.training import ensure_registries

    ensure_registries()
    register_visual_env_task("mjwarp")
    visual = _compose_task("mjwarp_visual")
    assert visual.training.task_name == "VisualParkourG1"
    assert visual.algo.iterations == 90001
    assert visual.algo.policy_type == "visual_parkour"
    assert visual.env.autoreset_cuda_graph is True
    assert visual.env.commands.motion.write_geom_sizes is True
    assert visual.env.commands.motion.goal_frames == 1
    assert str(visual.env.commands.motion.motion_files[0]).endswith(
        "data/parkour16/parkour16_g1_train.pt"
    )
    visual_config = build_learner_config(visual)
    visual_spec = model_spec_from_config(visual)
    assert visual_config.wm_batches == 10
    assert visual_config.pi_batch == 4096
    assert visual_spec["policy"]["name"] == "visual_parkour"
    assert visual_spec["policy"]["config"]["feature_dim"] == 128
    visual_override = build_env_override(visual)
    assert visual_override["scene"]["model_file"] == str(DEFAULT_PARKOUR_SCENE)
    assert visual_override["commands"]["motion"]["mjcf_path"] == str(DEFAULT_PARKOUR_MODEL)

    tracking = _compose_task("mjwarp")
    assert tracking.training.task_name == "G1SuperMimic"
    assert model_spec_from_config(tracking)["policy"]["name"] == "mlp"
    assert build_learner_config(tracking).wm_batches == 5
    assert "scene_supermimic.xml" in build_env_override(tracking)["scene"]["model_file"]


def test_visual_architecture_uses_shared_actor_factory():
    mdp = SimpleNamespace(
        obs_dim=93,
        history_length=10,
        codec=SimpleNamespace(action_dim=29),
        depth=SimpleNamespace(config=SimpleNamespace(height=58, width=87)),
    )
    spec = {
        "policy": {
            "name": "visual_parkour",
            "version": 1,
            "config": {
                "latent_dim": 4,
                "hidden": [8],
                "feature_dim": 16,
                "latent_bc_weight": 0.1,
            },
        }
    }
    actor = actor_factory_for_spec(spec)(mdp, SuperMimicConfig(no_sync=True))
    assert isinstance(actor, MultiEncoderAE)
    assert actor.slot_ranges(100) == [(0, 50), (50, 100)]


def test_visual_legacy_checkpoint_is_recovered_from_task_contract():
    checkpoint = {
        "format": 2,
        "config": {"z_dim": 32, "policy_hidden": [2048, 1024, 512, 256]},
        "task": {"goal_dim": 5716, "aux": {"terrain_id": {}, "camera_noise": {}}},
    }
    assert is_visual_checkpoint(checkpoint)
    spec = model_spec_from_checkpoint(checkpoint)
    assert spec["policy"]["name"] == "visual_parkour"
    assert spec["policy"]["config"]["feature_dim"] == 128


def test_visual_packaged_mjcf_resolves_shared_meshes_and_all_obstacle_slots():
    assert resolve_visual_mjcf_path(
        "tasks/src/unisupermimic_g1/assets/robots/g1/parkour_g1.xml"
    ) == str(DEFAULT_PARKOUR_MODEL)
    assert resolve_visual_scene_path(
        "tasks/src/unisupermimic_g1/assets/robots/g1/scene_parkour_g1_boxes.xml"
    ) == str(DEFAULT_PARKOUR_SCENE)
    assert 'meshdir="assets"' in DEFAULT_PARKOUR_MODEL.read_text(encoding="utf-8")

    import mujoco

    model = mujoco.MjModel.from_xml_path(str(DEFAULT_PARKOUR_SCENE))
    for slot in range(16):
        name = f"parkour_box_{slot:02d}"
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert model.body_mocapid[body_id] >= 0
        assert model.geom_contype[geom_id] == 2
        assert model.geom_conaffinity[geom_id] == 0
    assert G1_MODEL_DIR == DEFAULT_PARKOUR_MODEL.parent


def test_missing_mjcf_mesh_files_resolves_meshdir_from_model_location(tmp_path):
    model = tmp_path / "robot.xml"
    model.write_text(
        '<mujoco><compiler meshdir="meshes"/><asset><mesh file="robot.stl"/></asset></mujoco>',
        encoding="utf-8",
    )
    mesh = tmp_path / "meshes" / "robot.stl"
    assert missing_mjcf_mesh_files(model) == (mesh,)
    mesh.parent.mkdir()
    mesh.touch()
    assert missing_mjcf_mesh_files(model) == ()


def test_prepare_robot_assets_reports_non_directory_mesh_path(tmp_path, monkeypatch):
    import unisupermimic_g1.prepare as prepare

    mesh_path = tmp_path / "assets"
    mesh_path.write_text("blocking file", encoding="utf-8")
    monkeypatch.setattr(
        prepare,
        "_load_robot_preparer",
        lambda: SimpleNamespace(MESH_DIR=mesh_path),
    )
    with pytest.raises(NotADirectoryError, match="exists but is not a directory"):
        prepare.prepare_robot_assets()


@pytest.mark.parametrize("dataset", ["php5", "parkour16"])
def test_visual_dataset_prepare_verifies_extracts_and_packs_both_splits(
    tmp_path, monkeypatch, dataset
):
    import unisupermimic_g1.prepare as prepare

    monkeypatch.setattr(prepare, "prepare_robot_assets", lambda: None)
    original = prepare.VISUAL_ARCHIVES[dataset]
    member = original["member"]
    dataset_dir = tmp_path / dataset
    raw = tmp_path / "source" / member
    for split in ("train", "test"):
        split_dir = raw / split
        split_dir.mkdir(parents=True)
        np.savez(
            split_dir / f"{split}_motion.npz",
            fps=np.array(50.0),
            body_pos_w=np.zeros((2, 1, 3), dtype=np.float32),
            body_quat_w=np.tile(np.array([[[1.0, 0.0, 0.0, 0.0]]], dtype=np.float32), (2, 1, 1)),
            body_lin_vel_w=np.zeros((2, 1, 3), dtype=np.float32),
            body_ang_vel_w=np.zeros((2, 1, 3), dtype=np.float32),
            joint_pos=np.zeros((2, 29), dtype=np.float32),
            joint_vel=np.zeros((2, 29), dtype=np.float32),
            vel_cmd=np.zeros((2, 15), dtype=np.float32),
        )
        np.save(
            split_dir / f"{split}_terrain.npy",
            np.zeros((1, 10, 10), dtype=np.float32),
        )
    archive = dataset_dir / original["archive"]
    archive.parent.mkdir(parents=True)
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.add(raw, arcname=member)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest = {
        **original,
        "size": archive.stat().st_size,
        "sha256": digest,
        "train": 1,
        "test": 1,
    }
    monkeypatch.setitem(prepare.VISUAL_ARCHIVES, dataset, manifest)

    _prepare_php_dataset(dataset, tmp_path)
    _prepare_php_dataset(dataset, tmp_path)
    expected_prefix = "php_g1" if dataset == "php5" else "parkour16_g1"
    assert (dataset_dir / f"{expected_prefix}_train.pt").is_file()
    assert (dataset_dir / f"{expected_prefix}_test.pt").is_file()
    for split in ("train", "test"):
        files = list((dataset_dir / manifest["terrain_dir"] / split).glob("*.npz"))
        assert len(files) == 1


def test_visual_dataset_prepare_copies_official_combined_motion_terrain_clips(
    tmp_path, monkeypatch
):
    import unisupermimic_g1.prepare as prepare

    monkeypatch.setattr(prepare, "prepare_robot_assets", lambda: None)
    original = prepare.VISUAL_ARCHIVES["php5"]
    dataset_dir = tmp_path / "php5"
    raw = tmp_path / "source" / original["member"]
    for split in ("train", "test"):
        split_dir = raw / split
        split_dir.mkdir(parents=True)
        np.savez(
            split_dir / f"{split}_combined.npz",
            fps=np.array(50.0),
            root_pos_w=np.zeros((2, 3), dtype=np.float32),
            root_quat_w=np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (2, 1)),
            root_lin_vel_w=np.zeros((2, 3), dtype=np.float32),
            root_ang_vel_w=np.zeros((2, 3), dtype=np.float32),
            joint_pos=np.zeros((2, 29), dtype=np.float32),
            joint_vel=np.zeros((2, 29), dtype=np.float32),
            terrain_boxes=np.zeros((1, 10, 10), dtype=np.float32),
            vel_cmd=np.zeros((2, 15), dtype=np.float32),
        )
    archive = dataset_dir / original["archive"]
    archive.parent.mkdir(parents=True)
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.add(raw, arcname=original["member"])
    manifest = {
        **original,
        "size": archive.stat().st_size,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "train": 1,
        "test": 1,
    }
    monkeypatch.setitem(prepare.VISUAL_ARCHIVES, "php5", manifest)

    _prepare_php_dataset("php5", tmp_path)
    _prepare_php_dataset("php5", tmp_path)

    for split in ("train", "test"):
        output = dataset_dir / manifest["terrain_dir"] / split / f"{split}_combined.npz"
        assert output.is_file()
    assert (dataset_dir / manifest["train_library"]).is_file()
    assert (dataset_dir / manifest["test_library"]).is_file()


def test_visual_archive_validation_rejects_bad_hash_and_path_traversal(tmp_path):
    payload = tmp_path / "archive.bin"
    payload.write_bytes(b"trusted")
    manifest = {"size": payload.stat().st_size, "sha256": "0" * 64}
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _verify_archive(payload, manifest)

    unsafe = tmp_path / "unsafe.tar.gz"
    with tarfile.open(unsafe, "w:gz") as bundle:
        info = tarfile.TarInfo("php_g1_npz_split/../../outside.txt")
        data = b"bad"
        info.size = len(data)
        import io

        bundle.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="unsafe or unexpected"):
        _extract_archive(unsafe, tmp_path / "out", "php_g1_npz_split")
    assert not (tmp_path / "outside.txt").exists()


@pytest.mark.parametrize("dataset", ["php5", "parkour16"])
def test_visual_eval_restores_the_matching_test_split(tmp_path, monkeypatch, dataset):
    import unisupermimic_g1.visual.unilab_env as visual_env

    dataset_root = tmp_path / "data" / dataset
    library = dataset_root / ("php_g1_train.pt" if dataset == "php5" else "parkour16_g1_train.pt")
    terrain = dataset_root / (
        "php_g1_npz_split/train" if dataset == "php5" else "php_stage6_split/train"
    )
    cfg = _compose_task("mjwarp_visual")
    OmegaConf.set_struct(cfg, False)
    OmegaConf.update(cfg, "env.commands.motion.motion_files", [str(library)], merge=False)
    OmegaConf.update(cfg, "env.commands.motion.terrain_dir", str(terrain), merge=False)
    captured = {}

    def fake_builder(config, **kwargs):
        captured["config"] = config
        captured.update(kwargs)
        return "env"

    monkeypatch.setattr(visual_env, "build_visual_env_from_config", fake_builder, raising=False)
    result = _make_visual_eval_env(
        tmp_path / "run",
        {"run": {"task": "VisualParkourG1"}, "config": OmegaConf.to_container(cfg, resolve=True)},
        backend="mujoco",
        num_envs=None,
        default_num_envs=16_384,
    )
    assert result == "env"
    motion = captured["config"].env.commands.motion
    assert str(motion.motion_files[0]).endswith(
        "/php_g1_test.pt" if dataset == "php5" else "/parkour16_g1_test.pt"
    )
    assert str(motion.terrain_dir).endswith("/test")
    assert captured["backend"] == "mujoco"
    assert captured["eval_mode"] is True
    assert captured["num_envs"] == (30 if dataset == "php5" else 296)
