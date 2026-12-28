import torch

from unisupermimic_g1.visual.terrain.boxes import footprint, height, padding_boxes, signed_distance
from unisupermimic_g1.visual.terrain.probe import TerrainProbe


def test_box_signed_distance_and_ground_normal():
    box = torch.tensor([[0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]])
    points = torch.tensor([[[0.0, 0.0, 1.5], [0.0, 0.0, 0.6], [2.0, 0.0, 0.0]]])
    distance, normal = signed_distance(points, box[:, None].expand(-1, points.shape[1], -1))
    assert torch.allclose(distance, torch.tensor([[0.5, -0.4, 0.0]]))
    assert torch.allclose(normal[0, 1], torch.tensor([0.0, 0.0, 1.0]))


def test_terrain_probe_uses_selected_body_pose_contract():
    class SelectedPose:
        def __init__(self):
            self.indices = None

        def __call__(self, aux, joints):
            raise AssertionError("full-body FK should not run")

        def selected(self, aux, joints, indices):
            del joints
            self.indices = indices
            positions = aux[:, None, :3].expand(-1, len(indices), -1)
            quaternions = aux.new_tensor([1.0, 0.0, 0.0, 0.0]).expand(aux.shape[0], len(indices), 4)
            return positions, quaternions

    pose = SelectedPose()
    probe = TerrainProbe(
        pose,
        torch.tensor([[[2.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]]),
        torch.tensor([6, 12, 6]),
        torch.zeros(3, 3),
        torch.full((3,), 0.1),
    )
    aux = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    assert probe(aux, torch.zeros(1, 1), torch.zeros(1, dtype=torch.long)).shape == (1, 12)
    assert pose.indices == (6, 12, 6)


def test_footprint_and_height_ignore_padding():
    box = torch.tensor([[[0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]])
    boxes = torch.cat((box, padding_boxes(1).unsqueeze(0)), dim=1)
    xy = torch.tensor([[[0.0, 0.0], [2.0, 0.0]]])
    assert footprint(xy, boxes)[0, 0].tolist() == [True, False]
    assert torch.allclose(height(xy, boxes), torch.tensor([[1.0, 0.0]]))
