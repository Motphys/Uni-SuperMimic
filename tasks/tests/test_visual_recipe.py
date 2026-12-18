"""SuperVisualMimic recipe composition and reference hyperparameter tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir


@pytest.mark.parametrize(
    ("name", "iterations", "checkpoint_every", "dataset"),
    (
        ("visual_parkour", 90001, 5000, "parkour16"),
        ("visual_php", 20001, 2500, "php5"),
    ),
)
def test_visual_recipe_reference_contract(
    name: str, iterations: int, checkpoint_every: int, dataset: str
) -> None:
    config_dir = Path(__file__).parents[1] / "src" / "unisupermimic_g1" / "conf" / "supermimic"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        cfg = compose(config_name=name)
    assert cfg.training.task_name == "G1SuperVisualMimic"
    assert cfg.training.sim_backend == "mjwarp"
    assert cfg.algo.policy_type == "visual"
    assert cfg.algo.iterations == iterations
    assert cfg.algo.collect_once_per_iteration is True
    assert cfg.algo.collect_graph is True
    assert cfg.algo.ckpt_every == checkpoint_every
    assert cfg.algo.num_envs == 4096
    assert cfg.algo.wm_batches == 10
    assert cfg.algo.wm_batch == 2048
    assert cfg.algo.pi_batch == 4096
    assert cfg.algo.lr == pytest.approx(2e-4)
    assert cfg.algo.lr_schedule == "constant"
    assert cfg.algo.pi_ema == 0.0
    assert cfg.algo.action_noise_std == pytest.approx(0.1)
    assert cfg.algo.amp == "none"
    assert cfg.env.commands.motion.motion_files == [f"data/library/{dataset}_train.pt"]
    assert cfg.env.commands.motion.variants == list(range(8))
    assert cfg.env.commands.motion.depth_lag == [3, 4]
    assert len(cfg.env.scene.entities) == 18
    assert cfg.env.actions.joint_pos._target_.endswith("VisualActionCfg")
    assert set(cfg.env.events) == {"startup_context"}
    startup = cfg.env.events.startup_context
    assert startup.mode == "startup"
    assert startup.func.endswith("VisualContextEvent")
    assert "ground_asset_cfg" not in startup.params
    foot_geoms = list(startup.params.asset_cfg.geom_names)
    assert foot_geoms == [
        f"{side}_foot{index}_collision" for side in ("left", "right") for index in range(1, 8)
    ]
