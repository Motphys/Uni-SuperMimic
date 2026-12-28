import xml.etree.ElementTree as ET
from importlib.resources import files

from unisupermimic_g1.robot import G1_JOINT_NAMES, motor_of
from unisupermimic_g1.visual.assets import prepare_parkour_g1_asset


def test_generated_parkour_asset_uses_reference_collision_contract(tmp_path):
    source = files("unilab.assets.robots.g1").joinpath("g1_sphere_hand.xml")
    target = prepare_parkour_g1_asset(source, tmp_path / "parkour_g1.xml")
    root = ET.parse(target).getroot()
    collision_default = root.find("./default/default/default[@class='collision']/geom")
    assert collision_default is not None
    assert collision_default.get("contype") == "1"
    assert collision_default.get("conaffinity") == "3"
    assert root.find("option").get("timestep") == "0.005"

    active = [
        geom
        for geom in root.findall(".//geom")
        if geom.get("class") in {"collision", "foot", "foot_capsule"}
        or geom.get("name", "").endswith("_hand_collision")
    ]
    assert all(geom.get("type", "capsule") != "mesh" for geom in active)
    for side in ("left", "right"):
        hand = root.find(f".//geom[@name='{side}_hand_collision']")
        assert hand is not None
        assert hand.get("type") == "sphere"
        assert hand.get("size") == "0.04"
        assert hand.get("pos") == "0.051 -0.003 0"
        assert hand.get("contype") == "1"
        assert hand.get("conaffinity") == "3"

    joints = {joint.get("name"): joint for joint in root.findall(".//joint")}
    for name in G1_JOINT_NAMES:
        assert float(joints[name].get("armature")) == motor_of(name)[2]


def test_generated_parkour_asset_keeps_reference_contact_excludes(tmp_path):
    source = files("unilab.assets.robots.g1").joinpath("g1_sphere_hand.xml")
    target = prepare_parkour_g1_asset(source, tmp_path / "parkour_g1.xml")
    root = ET.parse(target).getroot()
    excludes = {
        (item.get("body1"), item.get("body2")) for item in root.findall("./contact/exclude")
    }
    assert ("left_elbow_link", "left_wrist_pitch_link") in excludes
    assert ("right_elbow_link", "right_wrist_pitch_link") in excludes
    assert ("pelvis", "left_hip_roll_link") in excludes
    assert ("pelvis", "right_hip_roll_link") in excludes
