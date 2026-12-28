"""UniLab adapter for the fixed-capacity parkour obstacle pool.

This module imports UniLab lazily. The pure geometry package remains usable on
machines without UniLab, while the adapter uses only Entity/ResetState public
write methods and never mutates backend arrays directly.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from .boxes import BOX_DIM


def box_name(slot: int) -> str:
    """Return the stable logical entity name for one obstacle slot."""
    if isinstance(slot, bool) or slot < 0:
        raise ValueError(f"slot must be non-negative, got {slot!r}")
    return f"parkour_box_{slot:02d}"


def box_entity_configs(count: int = 16, *, composed: bool = False) -> dict[str, Any]:
    """Build UniLab ``EntityCfg`` declarations for mocap box entities."""
    if count <= 0:
        raise ValueError("count must be positive")
    from unilab.base.entity import EntityCfg

    configs = {}
    for slot in range(count):
        name = box_name(slot)
        local_name = "box" if composed else name
        prefix = f"{name}/" if composed else ""
        configs[name] = EntityCfg(
            root_body_name=f"{prefix}{local_name}",
            body_names=(f"{prefix}{local_name}",),
            geom_names=(f"{prefix}{local_name}",),
            physical_entity=name if composed else None,
        )
    return configs


def mocap_entity_xml(body_name: str = "box", geom_name: str = "box") -> str:
    """Return a standalone one-body MJCF source for a composed box entity."""
    return (
        '<mujoco model="parkour_box">'
        '<worldbody><body name="%s" mocap="true" pos="0 0 -1000">'
        '<geom name="%s" type="box" size="0.05 0.05 0.05" contype="2" conaffinity="0" condim="3" friction="0.9 0.005 0.0001"/>'
        "</body></worldbody></mujoco>"
    ) % (body_name, geom_name)


def mocap_box_xml(count: int = 16) -> str:
    """Return XML body/geom declarations for a fixed pool of yaw-only boxes."""
    if count <= 0:
        raise ValueError("count must be positive")
    parts = []
    for slot in range(count):
        name = box_name(slot)
        parts.append(
            f'<body name="{name}" mocap="true" pos="0 0 -1000">'
            f'<geom name="{name}" type="box" size="0.05 0.05 0.05" contype="2" conaffinity="0" condim="3" friction="0.9 0.005 0.0001"/>'
            "</body>"
        )
    return "\n".join(parts)


def materialize_scene_xml(
    source: str | Path, target: str | Path, count: int = 16, *, overwrite: bool = False
) -> Path:
    """Create a parkour scene XML by inserting the fixed box pool into ``worldbody``.

    The source asset is copied textually and never modified in place. Existing
    targets are protected unless ``overwrite=True`` is explicitly requested.
    """
    source_path, target_path = Path(source), Path(target)
    if target_path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing scene: {target_path}")
    xml = source_path.read_text(encoding="utf-8")
    marker = "</worldbody>"
    if xml.count(marker) != 1:
        raise ValueError(f"expected exactly one </worldbody> in {source_path}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(
        xml.replace(marker, mocap_box_xml(count) + "\n" + marker), encoding="utf-8"
    )
    return target_path


class UniLabTerrainBoxWriter:
    """Write selected box rows through UniLab's reset transaction API."""

    def __init__(
        self,
        entities: Sequence[Any],
        *,
        term_name: str = "terrain_boxes",
        write_sizes: bool = True,
        use_mocap: bool = True,
        tensor_backend: Any | None = None,
    ):
        if not entities:
            raise ValueError("at least one box entity is required")
        self.entities = tuple(entities)
        self.term_name = term_name
        self.write_sizes = write_sizes
        self.use_mocap = use_mocap
        self.tensor_backend = tensor_backend
        self._bound = False

    def bind(self) -> None:
        """Bind geom-size and pose columns before reset transactions."""
        if self._bound:
            return
        if self.write_sizes:
            self.bind_sizes()
        for entity in self.entities:
            body_name = entity.root_body_name
            if body_name is None:
                raise ValueError(f"box entity {entity.name!r} has no root_body_name")
            if self.use_mocap:
                entity.bind_mocap_pose_write(body_name, term_name=self.term_name)
        self._bound = True

    def bind_sizes(self) -> None:
        """Bind model geom-size columns for a separate reset transaction."""
        for entity in self.entities:
            entity.bind_geom_size_write(term_name=self.term_name)

    def place(
        self,
        boxes: torch.Tensor,
        env_ids: torch.Tensor,
        env_origins: torch.Tensor,
        reset_mask: torch.Tensor | None = None,
    ) -> None:
        """Stage selected rows of ``(N,K,10)`` full-size boxes for reset commit.

        The caller must invoke this inside an active UniLab reset transaction.
        ``env_origins`` is added to box centres; geom sizes are converted from
        the dataset's full-size convention to MuJoCo's half-size convention.
        """
        if not self._bound:
            raise RuntimeError("bind() must run before place()")
        if boxes.ndim != 3 or boxes.shape[1] != len(self.entities) or boxes.shape[2] != BOX_DIM:
            raise ValueError(
                f"boxes must have shape (N,{len(self.entities)},10), got {boxes.shape}"
            )
        if env_ids.ndim != 1 or env_ids.shape[0] != boxes.shape[0]:
            raise ValueError("env_ids must have one row per box batch entry")
        if env_origins.shape != (boxes.shape[0], 3):
            raise ValueError("env_origins must have shape (N,3)")
        if reset_mask is not None and (
            reset_mask.shape != (boxes.shape[0],)
            or reset_mask.dtype != torch.bool
            or reset_mask.device != boxes.device
        ):
            raise ValueError("reset_mask must be a device-local bool tensor with shape (N,)")
        poses = torch.cat((boxes[..., :3] + env_origins[:, None], boxes[..., 3:7]), dim=-1)
        sizes = 0.5 * boxes[..., 7:10]
        for slot, entity in enumerate(self.entities):
            if self.write_sizes:
                if reset_mask is not None:
                    entity.write_geom_size_tensor_mask(
                        reset_mask,
                        sizes[:, slot : slot + 1].contiguous(),
                        term_name=self.term_name,
                    )
                else:
                    entity.write_geom_size_to_sim(
                        sizes[:, slot : slot + 1], env_ids=env_ids, term_name=self.term_name
                    )
            if self.use_mocap:
                body_name = entity.root_body_name
                if reset_mask is not None:
                    entity.write_mocap_pose_tensor_mask(
                        reset_mask,
                        poses[:, slot].contiguous(),
                        term_name=self.term_name,
                    )
                elif self.tensor_backend is not None:
                    self.tensor_backend.set_mocap_pose_tensor(
                        body_name, env_ids, poses[:, slot].contiguous()
                    )
                else:
                    entity.write_mocap_pose_to_sim(
                        poses[:, slot].detach(), env_ids, term_name=self.term_name
                    )
            else:
                entity.write_root_link_pose_to_sim(poses[:, slot], env_ids)
        if self.tensor_backend is not None and hasattr(
            self.tensor_backend, "flush_mocap_tensor_scatter"
        ):
            self.tensor_backend.flush_mocap_tensor_scatter()

    def place_sizes(self, boxes: torch.Tensor, env_ids: torch.Tensor) -> None:
        """Stage only geom sizes; call inside a separate active reset transaction."""
        if boxes.ndim != 3 or boxes.shape[1] != len(self.entities) or boxes.shape[2] != BOX_DIM:
            raise ValueError(
                f"boxes must have shape (N,{len(self.entities)},10), got {boxes.shape}"
            )
        sizes = 0.5 * boxes[..., 7:10]
        for slot, entity in enumerate(self.entities):
            entity.write_geom_size_to_sim(
                sizes[:, slot : slot + 1], env_ids=env_ids, term_name=self.term_name
            )


__all__ = [
    "UniLabTerrainBoxWriter",
    "box_entity_configs",
    "box_name",
    "materialize_scene_xml",
    "mocap_box_xml",
    "mocap_entity_xml",
]
