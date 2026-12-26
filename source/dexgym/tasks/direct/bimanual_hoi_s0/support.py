"""What carries the object at each reference frame, and reset disturbances that respect it.

An object on the table can only be displaced within the table plane and turned about the vertical; an object in the
hands can be displaced in any direction, but never into the table. Without a table nothing changes.
"""

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import torch

REST_CLEARANCE_M = .004  # reference lowest point below this: the object rests on the table


def object_vertices(model, layout):
    """Convex-hull vertices of the object's collision geometry in the body frame."""
    points = []
    for geom in layout.object_geom_ids:
        kind, size = model.geom_type[geom], model.geom_size[geom]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            local = model.mesh_vert[model.mesh_vertadr[mesh]:][:model.mesh_vertnum[mesh]]
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            local = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size
        else:
            raise ValueError("Support needs mesh or box collision geometry")
        points.append(Rotation.from_quat(model.geom_quat[geom], scalar_first=True).apply(local) + model.geom_pos[geom])
    points = np.concatenate(points)
    return points[ConvexHull(points).vertices]


class TableSupport:
    def __init__(self, model, layout, reference, device):
        self.vertices = torch.as_tensor(object_vertices(model, layout), dtype=torch.float32, device=device)
        pose = torch.as_tensor(np.array(reference.object_pose_ref), dtype=torch.float32, device=device)
        self.lowest_ref = self.lowest(pose)
        self.resting = self.lowest_ref < REST_CLEARANCE_M

    def lowest(self, pose):
        """Height of the lowest object point above the table for XYZW poses (n, 7)."""
        x, y, z, w = pose[:, 3:].unbind(-1)
        third_row = torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1)
        return pose[:, 2] + (third_row @ self.vertices.T).amin(-1)

    def lift(self, pose, allowed):
        """Upward correction that keeps the object no deeper in the table than `allowed` (the reference height)."""
        return (allowed.clamp_max(0.) - self.lowest(pose)).clamp_min(0.)

    def direction(self, vector, resting):
        """Unit displacement: within the table plane where the object rests."""
        flat = torch.cat((vector[:, :2], torch.zeros_like(vector[:, :1])), -1)
        return torch.nn.functional.normalize(torch.where(resting[:, None], flat, vector), dim=-1)

    def axis(self, vector, resting):
        """Unit rotation axis: the vertical where the object rests."""
        up = torch.zeros_like(vector)
        up[:, 2] = torch.where(vector[:, 2] < 0, -1., 1.)
        return torch.where(resting[:, None], up, torch.nn.functional.normalize(vector, dim=-1))
