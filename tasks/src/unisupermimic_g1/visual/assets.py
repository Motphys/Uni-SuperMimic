"""Build the task-local G1 parkour MJCF without modifying the tracking asset."""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from unisupermimic_g1.robot import G1_JOINT_NAMES, motor_of


def prepare_parkour_g1_asset(
    source: str | Path,
    target: str | Path,
    *,
    mesh_dir: str | Path | None = None,
    meshdir: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Create the primitive-collision G1 asset used by visual parkour.

    The UniLab sphere-hand source supplies the same sphere/capsule collision
    topology as the pinned reference. This cold-path transform applies the
    SuperMimic motor armatures/PD gains, parkour collision affinity, the
    reference hand hemispheres and the 5 ms simulation period. The source is
    never modified.
    """
    source_path, target_path = Path(source).resolve(), Path(target).resolve()
    if target_path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing parkour asset: {target_path}")
    tree = ET.parse(source_path)
    root = tree.getroot()
    compiler = root.find("compiler")
    if compiler is None:
        raise ValueError(f"{source_path}: missing compiler")
    compiler.set(
        "meshdir",
        meshdir
        if meshdir is not None
        else str(Path(mesh_dir).resolve() if mesh_dir else source_path.parent / "assets"),
    )
    option = root.find("option")
    if option is None:
        raise ValueError(f"{source_path}: missing option")
    option.set("timestep", "0.005")

    joints = {joint.get("name"): joint for joint in root.findall(".//joint") if joint.get("name")}
    for name in G1_JOINT_NAMES:
        joint = joints.get(name)
        if joint is None:
            raise ValueError(f"{source_path}: missing joint {name}")
        _, _, armature = motor_of(name)
        joint.set("armature", f"{armature:.12g}")
        joint.set("frictionloss", "0")

    actuators = {
        actuator.get("joint"): actuator
        for actuator in root.findall("./actuator/position")
        if actuator.get("joint")
    }
    for name in G1_JOINT_NAMES:
        actuator = actuators.get(name)
        if actuator is None:
            raise ValueError(f"{source_path}: missing position actuator {name}")
        effort, velocity, armature = motor_of(name)
        natural_frequency = 20.0 * 3.1415926535
        damping_ratio = 2.0
        kp = armature * natural_frequency**2
        kd = 2.0 * damping_ratio * armature * natural_frequency
        actuator.set("kp", f"{kp:.12g}")
        actuator.set("kv", f"{kd:.12g}")
        actuator.set("forcerange", f"{-effort:g} {effort:g}")
        actuator.set("ctrlrange", f"{-velocity:g} {velocity:g}")

    collision_default = root.find("./default/default/default[@class='collision']/geom")
    if collision_default is None:
        raise ValueError(f"{source_path}: missing collision defaults")
    collision_default.set("contype", "1")
    collision_default.set("conaffinity", "3")

    hands = {
        "left_hand_collision": "0.051 -0.003 0",
        "right_hand_collision": "0.051 -0.003 0",
    }
    for name, position in hands.items():
        geom = root.find(f".//geom[@name='{name}']")
        if geom is None:
            raise ValueError(f"{source_path}: missing hand collision {name}")
        geom.set("type", "sphere")
        geom.set("size", "0.04")
        geom.set("pos", position)
        geom.set("contype", "1")
        geom.set("conaffinity", "3")
        geom.set("condim", "3")
        geom.set("friction", "0.6 0.005 0.0001")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(target_path, encoding="unicode")
    return target_path


def prepare_parkour_scene(
    scene_source: str | Path,
    robot_target: str | Path,
    scene_target: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Point the existing G1 scene at a generated parkour robot MJCF."""
    source, target = Path(scene_source).resolve(), Path(scene_target).resolve()
    if target.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing parkour scene: {target}")
    xml = source.read_text(encoding="utf-8")
    includes = re.findall(r'<include file="([^"]+)"\s*/>', xml)
    if len(includes) != 1:
        raise ValueError(f"{source}: expected exactly one robot include")
    robot_relative = Path(os.path.relpath(Path(robot_target).resolve(), target.parent)).as_posix()
    xml = xml.replace(includes[0], robot_relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(xml, encoding="utf-8")
    return target


__all__ = ["prepare_parkour_g1_asset", "prepare_parkour_scene"]
