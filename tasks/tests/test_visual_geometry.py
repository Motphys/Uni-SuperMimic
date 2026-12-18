"""Numerical contracts of the UniRay depth adapter and analytic terrain probes."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from unisim.perception.ray_query import RayCasterCapabilities
from unisim.utils.math import matrix_from_quat, quat_from_euler_xyz

from unisupermimic_g1.visual.body_shape import fit_capsule
from unisupermimic_g1.visual.depth import (
    BodyCapsules,
    DepthCamera,
    DepthCameraCfg,
    DepthNoiseCfg,
    DepthSensorFeed,
    image_offset,
)
from unisupermimic_g1.visual.manager_terms import _fit_camera_capsules, _make_depth_camera
from unisupermimic_g1.visual.terrain import TerrainProbe, nearest_box, signed_distance

IDENTITY = torch.tensor([1.0, 0.0, 0.0, 0.0])


def _box(center=(2.0, 0.0, 0.5), size=(1.0, 1.0, 1.0)) -> torch.Tensor:
    return torch.tensor([*center, 1.0, 0.0, 0.0, 0.0, *size], dtype=torch.float32)


def _poses(batch: int, bodies: int) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.zeros(batch, bodies, 3)
    quat = IDENTITY.expand(batch, bodies, 4).clone()
    return pos, quat


def _cfg(**kwargs: Any) -> DepthCameraCfg:
    values = dict(
        height=2,
        width=3,
        focal=(2.0, 2.0),
        center=(1.5, 1.0),
        pitch=0.0,
        pos=(0.0, 0.0, 0.0),
        near=0.0,
        far=3.0,
    )
    values.update(kwargs)
    return DepthCameraCfg(**values)


class _FakeCaster:
    def __init__(self, num_envs: int, num_rays: int, **_kwargs: Any):
        self.num_envs = num_envs
        self.num_rays = num_rays
        self.closed = 0
        self.min_distance = None
        self.ray_filter = None

    def get_ray_capabilities(self) -> RayCasterCapabilities:
        return RayCasterCapabilities(
            supports_per_env_rays=True,
            supports_device_output=True,
            supports_tensor_pose_sync=True,
            supports_tensor_geometry_sync=True,
            supports_tensor_rays=True,
            torch_devices=("cpu",),
            stream_event_ownership="caller",
            supports_static_filter=True,
        )

    def materialize(self, _scene: Any) -> None:
        pass

    def bind_pose_layout(self, _body_names: Any) -> None:
        pass

    def update_geometry_tensor(self, geometry: Any, *, refit: bool = True) -> None:
        assert refit is False
        self.geometry = geometry

    def update_pose_tensor(self, pose: Any) -> None:
        self.pose = pose

    def trace_tensor(
        self,
        origins: torch.Tensor,
        directions: torch.Tensor,
        max_distance: float,
        *,
        min_distance: float,
        ray_filter: Any,
    ) -> Any:
        assert origins.shape == directions.shape == (self.num_envs, self.num_rays, 3)
        assert origins.is_contiguous() and directions.is_contiguous()
        self.origins, self.directions, self.max_distance = origins, directions, max_distance
        self.min_distance, self.ray_filter = min_distance, ray_filter
        radial = directions[..., 0].reciprocal()
        hit = torch.ones_like(radial, dtype=torch.bool)
        radial[..., 0] = 0.1
        hit[..., -1] = False
        return SimpleNamespace(distance=radial, hit=hit)

    def close(self) -> None:
        self.closed += 1


def _fake_camera(monkeypatch: pytest.MonkeyPatch, cfg: DepthCameraCfg):
    caster = _FakeCaster(1, cfg.height * cfg.width)
    monkeypatch.setattr("unisupermimic_g1.visual.depth._create_ray_caster", lambda **_kw: caster)
    camera = DepthCamera(_box().view(1, 1, 10), ("world", "torso_link"), cfg)
    return caster, camera


def test_default_camera_is_the_reference_off_center_d435i(monkeypatch) -> None:
    caster, camera = _fake_camera(monkeypatch, DepthCameraCfg())
    pos, quat = _poses(1, 2)
    try:
        image = camera(pos, quat, _box().view(1, 1, 10))
        assert image.shape == (1, 58 * 87)
        row, col = 28, 43
        ray = torch.tensor([1.0, 0.0, -0.5 / 53.465])
        ray = ray / ray.norm()
        c, s = math.cos(math.radians(27.0)), math.sin(math.radians(27.0))
        mount = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        torch.testing.assert_close(
            caster.directions[0, row * 87 + col], ray @ mount.T, atol=1.0e-6, rtol=0.0
        )
        assert caster.min_distance == 0.0
    finally:
        camera.close()


def test_near_clamp_miss_and_radial_to_optical_z_without_gradient(monkeypatch) -> None:
    caster, camera = _fake_camera(monkeypatch, _cfg(near=0.3))
    pos, quat = _poses(1, 2)
    pos.requires_grad_(True)
    boxes = _box().view(1, 1, 10).requires_grad_(True)
    try:
        image = camera(pos, quat, boxes)
        assert not image.requires_grad and pos.grad is None and boxes.grad is None
        assert caster.min_distance == 0.0
        expected_hit = (1.0 - 0.3) / 2.7 - 0.5
        torch.testing.assert_close(image[0, 0], torch.tensor(-0.5))
        torch.testing.assert_close(image[0, 1:-1], torch.full((4,), expected_hit))
        torch.testing.assert_close(image[0, -1], torch.tensor(0.5))
        excluded = caster.ray_filter.geom_mask(camera.collision)
        assert excluded.tolist() == [True, True]
    finally:
        camera.close()


def test_real_uniray_reads_per_env_boxes_and_capsules_and_excludes_camera_body() -> None:
    pytest.importorskip("warp")
    boxes = torch.stack([_box((3.0, 0.0, 0.5)), _box((4.0, 0.0, 0.5))]).unsqueeze(1)
    start = torch.tensor(
        [
            [[0.2, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.2, 0.0, 0.0], [1.0, 0.0, 0.0]],
        ]
    )
    end = start.clone()
    end[..., 2] = 1.0
    radius = torch.full((2, 2), 0.1)
    capsules = BodyCapsules(("torso_link", "limb"), start, end, radius)
    camera = DepthCamera(
        boxes,
        ("world", "torso_link", "limb"),
        _cfg(sees_robot=True),
        capsules=capsules,
    )
    pos, quat = _poses(2, 3)
    pos[:, 1, 2] = 0.5
    pos[1, 2, 0] = 1.0
    try:
        image = camera(pos, quat, boxes).view(2, 2, 3)
        expected = torch.tensor([0.9, 1.9]) / 3.0 - 0.5
        torch.testing.assert_close(image[:, 0, 1], expected, atol=2e-5, rtol=0)
        torch.testing.assert_close(image[:, 1, 1], expected, atol=2e-5, rtol=0)
    finally:
        camera.close()


def test_depth_noise_and_lag_interfaces_match_episode_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    quiet = DepthNoiseCfg(
        enabled=True,
        pixel_std=0.0,
        offset_std=0.0,
        edge_shuffle=0.0,
        edge_dropout=0.0,
        hole_share=0.0,
    )
    caster, camera = _fake_camera(monkeypatch, cfg=_cfg(noise=quiet))
    pos, quat = _poses(1, 2)
    try:
        clean = camera(pos, quat, _box().view(1, 1, 10), torch.zeros(1, 7))
        noisy = camera(pos, quat, _box().view(1, 1, 10), torch.zeros(1, 7))
        torch.testing.assert_close(clean, noisy)

        episode = torch.tensor([[0.0, 0.0, 0.0, 0.2, -0.1, 0.3, 0.0]])
        camera(pos, quat, _box().view(1, 1, 10), episode)
        tilt = (episode[:, 3:6] * camera._mount_tilt).unbind(-1)
        mount_rotation = matrix_from_quat(quat_from_euler_xyz(*tilt))
        expected = torch.einsum("rj,bkj->brk", camera._rays, mount_rotation)
        torch.testing.assert_close(caster.directions, expected, atol=1.0e-6, rtol=0.0)
    finally:
        camera.close()

    noise = torch.zeros(2, 7)
    noise[:, 6] = torch.tensor([-0.6827, 0.9545])
    assert image_offset(noise).tolist() == pytest.approx([-1.0, 2.0], abs=2e-3)

    feed = DepthSensorFeed(("world", "torso_link"), lag=(1, 1))
    first_pos, first_quat = _poses(1, 2)
    feed.advance(first_pos, first_quat)
    second_pos = first_pos + 4.0
    feed.advance(second_pos, first_quat)
    pose, episode = feed.read()
    torch.testing.assert_close(pose.pos_w, first_pos)
    torch.testing.assert_close(pose.quat_w, first_quat)
    assert episode.shape == (1, 7)


def test_signed_distance_and_normal_are_differentiable() -> None:
    boxes = _box((0.0, 0.0, 0.25), (1.0, 1.0, 0.5)).view(1, 1, 10)
    points = torch.tensor([[[0.0, 0.0, 0.65]]], requires_grad=True)
    dist, normal = signed_distance(points, nearest_box(points, boxes))
    torch.testing.assert_close(dist, torch.tensor([[0.15]]))
    torch.testing.assert_close(normal, torch.tensor([[[0.0, 0.0, 1.0]]]))
    dist.sum().backward()
    torch.testing.assert_close(points.grad, torch.tensor([[[0.0, 0.0, 1.0]]]))


def test_48_probes_return_192_clearance_and_faded_root_normal_features() -> None:
    point_body = torch.zeros(48, dtype=torch.long)
    point_local = torch.zeros(48, 3)
    point_local[:, 2] = 0.65
    point_radius = torch.full((48,), 0.05)
    probe = TerrainProbe(point_body, point_local, point_radius)
    body_pos = torch.zeros(1, 1, 3, requires_grad=True)
    body_quat = IDENTITY.view(1, 1, 4)
    boxes = _box((0.0, 0.0, 0.25), (1.0, 1.0, 0.5)).view(1, 1, 10)

    features = probe(body_pos, body_quat, boxes)
    assert features.shape == (1, 192)
    torch.testing.assert_close(features[0, :48], torch.full((48,), 0.4))
    torch.testing.assert_close(
        features[0, 48:].view(48, 3), torch.tensor([0.0, 0.0, 0.6]).expand(48, 3)
    )
    features[:, :48].sum().backward()
    torch.testing.assert_close(body_pos.grad, torch.tensor([[[0.0, 0.0, 192.0]]]))


def _visual_xml() -> str:
    root = Path(__file__).parents[1] / "src" / "unisupermimic_g1"
    return str(root / "assets" / "robots" / "g1" / "supervisualmimic.xml")


def test_mesh_capsule_fit_recovers_a_rotated_tube() -> None:
    rng = np.random.default_rng(0)
    angle = rng.uniform(0.0, 2.0 * np.pi, 4000)
    along = rng.uniform(-0.2, 0.2, 4000)
    tube = np.stack([along, 0.05 * np.cos(angle), 0.05 * np.sin(angle)], axis=1)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    offset = np.array([0.3, -0.2, 0.5])

    start, end, radius = fit_capsule(tube @ rotation.T + offset)

    assert radius == pytest.approx(0.05, rel=1e-3)
    assert np.linalg.norm(end - start) + 2 * radius == pytest.approx(0.4, rel=1e-2)
    assert 0.5 * (start + end) == pytest.approx(offset, abs=5e-3)
    axis = (end - start) / np.linalg.norm(end - start)
    assert abs(axis @ rotation[:, 0]) == pytest.approx(1.0, abs=1e-3)


def test_camera_uses_fitted_visual_mesh_capsules_without_its_own_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = ("world", "pelvis", "torso_link", "left_ankle_roll_link")
    capsules = _fit_camera_capsules(
        _visual_xml(), names, "torso_link", num_envs=2, device=torch.device("cpu")
    )
    assert capsules.body_names == ("pelvis", "left_ankle_roll_link")
    assert capsules.start.shape == capsules.end.shape == (2, 2, 3)
    assert capsules.radius.shape == (2, 2)
    assert (capsules.radius > 0).all()
    torch.testing.assert_close(capsules.start[0], capsules.start[1])
    torch.testing.assert_close(capsules.end[0], capsules.end[1])
    torch.testing.assert_close(capsules.radius[0], capsules.radius[1])

    captured: dict[str, Any] = {}

    class _Camera:
        def __init__(self, boxes, body_names, cfg, *, capsules):
            captured.update(boxes=boxes, body_names=body_names, cfg=cfg, capsules=capsules)

    monkeypatch.setattr("unisupermimic_g1.visual.depth.DepthCamera", _Camera)
    boxes = torch.zeros(2, 16, 10)
    camera = _make_depth_camera(boxes, names, _visual_xml(), depth_noise=True)
    assert isinstance(camera, _Camera)
    assert captured["cfg"].sees_robot is True
    assert captured["cfg"].noise.enabled is True
    assert captured["capsules"].body_names == capsules.body_names
    assert captured["boxes"] is boxes


def test_visual_collision_condim_and_foot_contact_priority_match_reference() -> None:
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(_visual_xml())
    collision_count = 0
    for geom in range(model.ngeom):
        name = model.geom(geom).name
        if not name.endswith("_collision"):
            continue
        collision_count += 1
        if "_foot" in name:
            assert model.geom_condim[geom] == 3
            assert model.geom_priority[geom] == 1
        else:
            assert model.geom_condim[geom] == 1
            assert model.geom_priority[geom] == 0
    assert collision_count == 33
