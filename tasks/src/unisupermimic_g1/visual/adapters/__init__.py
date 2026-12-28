"""Optional simulator adapters kept outside pure tensor modules."""

from .g1 import G1BodyPose, build_g1_terrain_probe

__all__ = ["G1BodyPose", "build_g1_terrain_probe"]
