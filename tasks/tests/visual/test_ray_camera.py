import pytest
import torch

from unisupermimic_g1.visual.perception.depth_noise import DepthNoiseConfig
from unisupermimic_g1.visual.perception.ray_camera import (
    RayCameraDepth,
    RayCameraDepthConfig,
    apply_mount_noise,
    max_ray_distance,
)


def _camera(noise: bool = False) -> RayCameraDepth:
    config = RayCameraDepthConfig(
        height=1,
        width=3,
        near=1.0,
        far=5.0,
        noise=DepthNoiseConfig(enabled=noise),
    )
    # The first and last rays are 60 degrees from the optical axis.  Raw
    # unit-ray distances therefore map to their z distance by cos(60)=0.5.
    directions = torch.tensor([[0.5, -0.8660254, 0.0], [1.0, 0.0, 0.0], [0.5, 0.8660254, 0.0]])
    return RayCameraDepth(directions, torch.tensor([1.0, 0.0, 0.0]), config)


def test_raw_ray_distance_becomes_optical_axis_distance():
    camera = _camera()
    raw = torch.tensor([[4.0, 3.0, 6.0]])
    optical = camera.optical_axis_distance(raw)
    torch.testing.assert_close(optical, torch.tensor([[2.0, 3.0, 3.0]]))


def test_near_far_clamp_and_normalization():
    camera = _camera()
    raw = torch.tensor([[1.0, 1.0, 20.0]])
    normalized = camera.process(raw)
    # optical distances clamp to [1, 5], then map to [-0.5, 0.5].
    torch.testing.assert_close(normalized, torch.tensor([[-0.5, -0.5, 0.5]]))


def test_noise_requires_episode_contract():
    camera = _camera(noise=True)
    with pytest.raises(ValueError, match="episode_noise"):
        camera.process(torch.ones(2, 3))


def test_ray_camera_rejects_invalid_ray_shape():
    camera = _camera()
    with pytest.raises(ValueError, match="raw RayScan distance"):
        camera.process(torch.ones(1, 2))


def test_ray_camera_suffix_processes_only_vision_rows():
    camera = _camera()
    raw = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    noise = torch.zeros(5, 7)

    suffix = camera.process_suffix(raw, noise, start=3)
    expected = camera.process(raw, noise[3:])

    torch.testing.assert_close(suffix, expected)


def test_ray_limit_covers_far_plane_at_every_pixel_angle():
    assert max_ray_distance(58, 87, 47.464, 53.465, 43.5, 28.0, 3.0) == pytest.approx(
        4.373406561448215
    )


def test_depth_noise_suffix_draws_randomness_for_selected_rows_only():
    camera = _camera(noise=True)
    depth = torch.ones(2, 1, 3)
    offsets = torch.zeros(9)
    torch.manual_seed(14)
    suffix = camera.noise.forward_suffix(depth, offsets, start=7)
    torch.manual_seed(14)
    selected = camera.noise(depth, offsets[7:])
    torch.testing.assert_close(suffix, selected)


def test_mount_noise_translates_and_tilts_unit_rays_in_body_frame():
    config = DepthNoiseConfig(
        enabled=True,
        mount_shift=0.1,
        mount_tilt=(0.0, 0.0, torch.pi / 2),
    )
    origins, directions = apply_mount_noise(
        torch.zeros(1, 1, 3),
        torch.tensor([[1.0, 0.0, 0.0]]),
        torch.eye(3).unsqueeze(0),
        torch.tensor([[0.5, -0.5, 0.25, 0.0, 0.0, 1.0, 0.0]]),
        config,
    )
    torch.testing.assert_close(origins, torch.tensor([[[0.05, -0.05, 0.025]]]))
    torch.testing.assert_close(directions, torch.tensor([[[0.0, 1.0, 0.0]]]), atol=1e-6, rtol=1e-6)
