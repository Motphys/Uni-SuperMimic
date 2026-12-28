import torch

from unisupermimic_g1.visual.terrain.unilab import (
    UniLabTerrainBoxWriter,
    box_name,
    materialize_scene_xml,
    mocap_box_xml,
)


class FakeEntity:
    root_body_name = "parkour_box_00"
    name = "parkour_box_00"

    def __init__(self):
        self.sizes = None
        self.poses = None
        self.masked_sizes = None
        self.masked_poses = None

    def bind_geom_size_write(self, **kwargs):
        del kwargs

    def bind_mocap_pose_write(self, body_name, **kwargs):
        assert body_name == self.root_body_name
        del kwargs

    def write_geom_size_to_sim(self, value, env_ids, **kwargs):
        self.sizes = (value, env_ids)
        del kwargs

    def write_mocap_pose_to_sim(self, value, env_ids, **kwargs):
        self.poses = (value, env_ids)
        del kwargs

    def write_geom_size_tensor_mask(self, reset_mask, value, **kwargs):
        self.masked_sizes = (reset_mask, value)
        del kwargs

    def write_mocap_pose_tensor_mask(self, reset_mask, value, **kwargs):
        self.masked_poses = (reset_mask, value)
        del kwargs


def test_box_writer_uses_full_to_half_size_and_env_origin():
    entity = FakeEntity()
    writer = UniLabTerrainBoxWriter([entity])
    writer.bind()
    box = torch.tensor([[[1.0, 2.0, 0.5, 1.0, 0.0, 0.0, 0.0, 2.0, 4.0, 6.0]]])
    writer.place(box, torch.tensor([3]), torch.tensor([[10.0, 20.0, 0.0]]))
    assert torch.allclose(entity.sizes[0], torch.tensor([[[1.0, 2.0, 3.0]]]))
    assert entity.poses[0].tolist() == [[11.0, 22.0, 0.5, 1.0, 0.0, 0.0, 0.0]]


def test_box_writer_uses_fixed_width_mask_without_selected_row_writes():
    entity = FakeEntity()
    writer = UniLabTerrainBoxWriter([entity])
    writer.bind()
    rows = torch.arange(4)
    reset_mask = torch.tensor([False, True, False, True])
    boxes = torch.zeros((4, 1, 10), dtype=torch.float32)
    boxes[..., 3] = 1.0
    boxes[..., 7:10] = torch.tensor([2.0, 4.0, 6.0])
    origins = torch.arange(12, dtype=torch.float32).reshape(4, 3)

    writer.place(boxes, rows, origins, reset_mask=reset_mask)

    assert entity.sizes is None
    assert entity.poses is None
    assert entity.masked_sizes[0] is reset_mask
    assert entity.masked_poses[0] is reset_mask
    torch.testing.assert_close(
        entity.masked_sizes[1], torch.tensor([[[1.0, 2.0, 3.0]]] * 4)
    )
    torch.testing.assert_close(entity.masked_poses[1][:, :3], origins)


def test_box_xml_has_fixed_pool_names(tmp_path):
    xml = mocap_box_xml(2)
    assert box_name(0) in xml and box_name(1) in xml
    assert 'mocap="true"' in xml
    source = tmp_path / "base.xml"
    target = tmp_path / "parkour.xml"
    source.write_text("<mujoco><worldbody></worldbody></mujoco>")
    materialize_scene_xml(source, target, count=2)
    generated = target.read_text()
    assert generated.count("parkour_box_") == 4
