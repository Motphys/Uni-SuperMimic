"""Adapters from the existing Uni-SuperMimic G1 kinematics to visual sensors."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

from unisupermimic.contracts.geometry import mat_to_quat

from ..terrain.probe import TerrainProbe


def _quat_mul(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    first_w, first_v = first[..., :1], first[..., 1:]
    second_w, second_v = second[..., :1], second[..., 1:]
    return torch.cat(
        (
            first_w * second_w - (first_v * second_v).sum(-1, keepdim=True),
            first_w * second_v + second_w * first_v + torch.cross(first_v, second_v, dim=-1),
        ),
        dim=-1,
    )


def _quat_rotate(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    vector_part = quaternion[..., 1:]
    cross = 2.0 * torch.cross(vector_part, vector, dim=-1)
    return vector + quaternion[..., :1] * cross + torch.cross(vector_part, cross, dim=-1)


class G1BodyPose:
    """Callable body-pose bridge backed by the existing G1Kinematics implementation."""

    def __init__(self, mjcf_path: str | Path, device: str | torch.device):
        from unisupermimic_g1.kinematics import G1Kinematics

        self.kinematics = G1Kinematics(str(mjcf_path), device, tracked=())
        self.body_names = tuple(self.kinematics.body_names)
        self._build_pose_paths()
        self._compiled_pose = self._compile_pose()

    def _build_pose_paths(self) -> None:
        """Pack body transforms by tree depth so each GPU launch handles every body."""
        kin = self.kinematics
        paths = []
        for body_index in range(kin.num_bodies):
            path = []
            while body_index >= 0:
                path.append(body_index)
                body_index = kin.parent[body_index]
            paths.append(path[::-1])
        depth = max(map(len, paths))
        paths = [[0] * (depth - len(path)) + path for path in paths]

        off_quat = mat_to_quat(kin.off_R)
        identity = torch.tensor((1.0, 0.0, 0.0, 0.0), device=kin.device)
        step_pos, step_quat, step_axis, step_joint = [], [], [], []
        for step in range(depth):
            positions, quaternions, axes, joints = [], [], [], []
            for path in paths:
                body_index = path[step]
                if body_index == 0:
                    positions.append(torch.zeros(3, device=kin.device))
                    quaternions.append(identity)
                    axes.append(torch.zeros(3, device=kin.device))
                    joints.append(-1)
                else:
                    positions.append(kin.off_p[body_index])
                    quaternions.append(off_quat[body_index])
                    axes.append(kin.axes[body_index])
                    joints.append(kin.joint_idx[body_index])
            step_pos.append(torch.stack(positions))
            step_quat.append(torch.stack(quaternions))
            step_axis.append(torch.stack(axes))
            step_joint.append(torch.tensor(joints, dtype=torch.long, device=kin.device))

        self._pose_depth = depth
        self._pose_body_count = kin.num_bodies
        self._pose_off_pos = torch.stack(step_pos)
        self._pose_off_quat = torch.stack(step_quat)
        self._pose_axes = torch.stack(step_axis)
        self._pose_joint_index = torch.stack(step_joint)

    def _compile_pose(
        self,
    ) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        if self.kinematics.device.type == "cuda":
            return torch.compile(self._pose_impl)
        return self._pose_impl

    def _pose_impl(
        self, aux_state: torch.Tensor, joint_pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = aux_state[..., :3].unsqueeze(1).expand(-1, self._pose_body_count, -1)
        rotations = (
            torch.nn.functional.normalize(aux_state[..., 3:7], dim=-1)
            .unsqueeze(1)
            .expand(-1, self._pose_body_count, -1)
        )
        for step in range(self._pose_depth):
            positions = positions + _quat_rotate(rotations, self._pose_off_pos[step].unsqueeze(0))
            joints = self._pose_joint_index[step]
            angles = joint_pos[:, joints.clamp(min=0)]
            angles = torch.where(joints.unsqueeze(0) >= 0, angles, torch.zeros_like(angles)) * 0.5
            joint_quat = torch.cat(
                (
                    angles.cos().unsqueeze(-1),
                    self._pose_axes[step].unsqueeze(0) * angles.sin().unsqueeze(-1),
                ),
                dim=-1,
            )
            rotations = _quat_mul(
                _quat_mul(rotations, self._pose_off_quat[step].unsqueeze(0)), joint_quat
            )
        return positions, rotations

    def __call__(
        self, aux_state: torch.Tensor, joint_pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._compiled_pose(aux_state, joint_pos)

    def selected(
        self,
        aux_state: torch.Tensor,
        joint_pos: torch.Tensor,
        body_indices: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return only requested body poses using their FK ancestor closure."""
        positions, rotations = self.kinematics.poses_selected(
            aux_state[..., :3],
            mat_to_quat_to_rotation(aux_state[..., 3:7]),
            joint_pos,
            body_indices,
        )
        return positions, mat_to_quat(rotations)

    def to(self, device: str | torch.device) -> "G1BodyPose":
        """Move the FK tensors for a learner-side imagination copy."""
        import copy

        new = copy.copy(self)
        new.kinematics = self.kinematics.to(device)
        new._pose_off_pos = self._pose_off_pos.to(device)
        new._pose_off_quat = self._pose_off_quat.to(device)
        new._pose_axes = self._pose_axes.to(device)
        new._pose_joint_index = self._pose_joint_index.to(device)
        new._compiled_pose = new._compile_pose()
        return new

    def body_index(self, name: str) -> int:
        try:
            return self.body_names.index(name)
        except ValueError as error:
            raise ValueError(f"G1 body {name!r} not found; available={self.body_names}") from error


def mat_to_quat_to_rotation(quat: torch.Tensor) -> torch.Tensor:
    from unisupermimic.contracts.geometry import quat_to_mat

    return quat_to_mat(quat)


def fit_visual_mesh_capsules(
    mjcf_path: str | Path, *, excluded_body: str
) -> tuple[tuple[str, ...], object, object, object]:
    """Fit the official one-capsule-per-mesh-body visual robot model."""
    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    body_names: list[str] = []
    starts: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    radii: list[float] = []
    for body in range(1, model.nbody):
        name = model.body(body).name
        if name == excluded_body:
            continue
        vertices = []
        for geom in range(model.ngeom):
            if (
                model.geom_bodyid[geom] != body
                or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH
            ):
                continue
            mesh = model.geom_dataid[geom]
            first = model.mesh_vertadr[mesh]
            local = model.mesh_vert[first : first + model.mesh_vertnum[mesh]]
            rotation = np.zeros(9)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
            vertices.append(local @ rotation.reshape(3, 3).T + model.geom_pos[geom])
        if not vertices:
            continue

        points = np.concatenate(vertices)
        centre = points.mean(axis=0)
        offsets = points - centre
        axis = np.linalg.svd(offsets, full_matrices=False)[2][0]
        along = offsets @ axis
        radius = float(np.median(np.linalg.norm(offsets - np.outer(along, axis), axis=1)))
        low, high = along.min() + radius, along.max() - radius
        if high < low:
            low = high = 0.5 * (along.min() + along.max())
        body_names.append(name)
        starts.append(centre + low * axis)
        ends.append(centre + high * axis)
        radii.append(radius)
    if not body_names:
        raise ValueError("G1 MJCF has no visual mesh bodies to fit as capsules")
    return tuple(body_names), np.stack(starts), np.stack(ends), np.asarray(radii)


def build_g1_terrain_probe(
    mjcf_path: str | Path,
    terrain_table: torch.Tensor,
    device: str | torch.device,
    reach: float = 0.25,
) -> TerrainProbe:
    """Build probe points from the G1 MJCF collision spheres/capsules."""
    import mujoco
    import numpy as np

    pose = G1BodyPose(mjcf_path, device)
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    rows: list[int] = []
    local: list[np.ndarray] = []
    radii: list[float] = []
    for geom in range(model.ngeom):
        body_name = model.body(int(model.geom_bodyid[geom])).name
        if body_name not in pose.body_names or model.geom_contype[geom] == 0:
            continue
        kind = model.geom_type[geom]
        center, size = model.geom_pos[geom], model.geom_size[geom]
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            points = [center]
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            matrix = np.zeros(9)
            mujoco.mju_quat2Mat(matrix, model.geom_quat[geom])
            axis = matrix.reshape(3, 3)[:, 2] * size[1]
            points = [center + axis, center - axis]
        else:
            continue
        row = pose.body_index(body_name)
        for point in points:
            rows.append(row)
            local.append(point.copy())
            radii.append(float(size[0]))
    if not local:
        raise ValueError("G1 MJCF has no supported collision sphere/capsule probes")
    return TerrainProbe(
        pose,
        terrain_table,
        torch.tensor(rows, dtype=torch.long, device=terrain_table.device),
        torch.tensor(np.stack(local), dtype=torch.float32, device=terrain_table.device),
        torch.tensor(radii, dtype=torch.float32, device=terrain_table.device),
        reach=reach,
    )


__all__ = ["G1BodyPose", "build_g1_terrain_probe", "fit_visual_mesh_capsules"]
