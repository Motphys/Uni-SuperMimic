"""Terrain geometry and crossing metrics for visual parkour."""

from .boxes import (
    BOX_DIM,
    box_clearance,
    footprint,
    height,
    nearest_box,
    padding_boxes,
    signed_distance,
)
from .probe import TerrainProbe
from .unilab import (
    UniLabTerrainBoxWriter,
    box_entity_configs,
    box_name,
    materialize_scene_xml,
    mocap_box_xml,
    mocap_entity_xml,
)

__all__ = [
    "BOX_DIM",
    "TerrainProbe",
    "UniLabTerrainBoxWriter",
    "box_entity_configs",
    "box_name",
    "materialize_scene_xml",
    "mocap_box_xml",
    "box_clearance",
    "footprint",
    "height",
    "nearest_box",
    "padding_boxes",
    "signed_distance",
]
