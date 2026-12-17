"""Register the G1 SuperMimic task with UniLab."""

from unilab.base import registry
from unilab.envs import ManagerBasedRlEnvCfg

from unisupermimic_g1.env import (
    SUPPORTED_BACKENDS,
    make_supermimic_env,
)
from unisupermimic_g1.visual.env import make_visual_env

TASK_NAME = "G1SuperMimic"
VISUAL_TASK_NAME = "G1SuperVisualMimic"

registry.register_env_config(TASK_NAME, ManagerBasedRlEnvCfg)
registry.register_env_config(VISUAL_TASK_NAME, ManagerBasedRlEnvCfg)
for backend in SUPPORTED_BACKENDS:
    registry.register_env(TASK_NAME, make_supermimic_env, sim_backend=backend)
registry.register_env(VISUAL_TASK_NAME, make_visual_env, sim_backend="mjwarp")

__all__ = ["TASK_NAME", "VISUAL_TASK_NAME"]
