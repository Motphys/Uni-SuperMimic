import torch

from unisupermimic_g1.visual.data.terrain_motion import BOX_POOL_SIZE
from unisupermimic_g1.visual.terrain.boxes import padding_boxes
from unisupermimic_g1.visual.terrain.crossing import Crossings, find_obstacles


def test_crossing_requires_entry_and_beyond_exit():
    boxes = padding_boxes(BOX_POOL_SIZE).unsqueeze(0)
    boxes[:, 0] = torch.tensor([1.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    path = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.5, 0.0], [2.0, 0.0], [2.5, 0.0]]])
    obstacles = find_obstacles(path, torch.tensor([5]), boxes, gap=1)
    crossing = Crossings(obstacles, boxes, beyond=0.2)
    crossing.update(path[:, 1], torch.ones(1, dtype=torch.bool))
    crossing.update(path[:, 2], torch.ones(1, dtype=torch.bool))
    crossing.update(path[:, 3], torch.ones(1, dtype=torch.bool))
    crossing.update(path[:, 4], torch.ones(1, dtype=torch.bool))
    assert crossing.crossed.item() == 1


def test_obstacle_membership_excludes_boxes_beside_reference_path():
    boxes = padding_boxes(BOX_POOL_SIZE).unsqueeze(0)
    boxes[:, 0] = torch.tensor([1.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    boxes[:, 1] = torch.tensor([1.0, 2.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    path = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.5, 0.0], [2.0, 0.0], [2.5, 0.0]]])

    obstacles = find_obstacles(path, torch.tensor([5]), boxes, gap=1)

    assert obstacles.boxes.shape == (1, 1, BOX_POOL_SIZE)
    assert obstacles.boxes[0, 0, 0]
    assert not obstacles.boxes[0, 0, 1]
