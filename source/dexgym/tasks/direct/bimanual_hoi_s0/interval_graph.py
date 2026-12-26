"""One control interval of the simulator as a single CUDA graph (part of DEXGYM_FUSED_STEP).

WarpBatch.step starts one graph per physics substep and, between them, a few dozen small kernels that place the wrists and reduce the
contacts, ten times over.  Here the wrist path of all substeps is computed first, and the ten substeps, each with its wrist placement,
the unchanged MuJoCo Warp step and the contact reduction, are one graph.  The physics and the results are the same.
"""

import torch
import warp as wp

from .contact_reduce import WarpContactReduction, _reduce
from .mdp import CONTACT_MAX_DISTANCE_M, CONTACT_MIN_REGION_LOAD_N, ContactSummary
from .physics.wrist_control import CONTROL_DT, SUBSTEPS


@wp.kernel
def _place_wrists(path: wp.array3d(dtype=float), substep: int, velocity: wp.array2d(dtype=float),
                  qpos_columns: wp.array(dtype=wp.int32), qvel_columns: wp.array(dtype=wp.int32),
                  qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float)):
    world = wp.tid()
    for i in range(qpos_columns.shape[0]):
        qpos[world, qpos_columns[i]] = path[substep, world, i]
    for i in range(qvel_columns.shape[0]):
        qvel[world, qvel_columns[i]] = velocity[world, i]


@wp.kernel
def _gather(load: wp.array(dtype=float), peak: wp.array(dtype=float), deepest: wp.array(dtype=float), failed: wp.array(dtype=wp.int32),
            overflow: wp.array2d(dtype=wp.int32), least_load: float,
            touching: wp.array2d(dtype=float), force: wp.array2d(dtype=float), depth: wp.array2d(dtype=float),
            overflowed: wp.array(dtype=wp.int32), bad: wp.array(dtype=wp.int32)):
    world = wp.tid()
    for i in range(12):
        slot = world * 12 + i
        if load[slot] > least_load:
            touching[world, i] = touching[world, i] + 1.0
        force[world, i] = wp.max(force[world, i], peak[slot])
    for i in range(3):
        depth[world, i] = wp.max(depth[world, i], deepest[world * 3 + i])
    for i in range(overflow.shape[1]):
        if overflow[world, i] != 0:
            overflowed[world] = 1
    if failed[world] != 0:
        bad[world] = 1


class IntervalGraph:
    def __init__(self, batch, path):
        """`path`: the function (previous wrist, goal wrist) -> (wrist qpos of every substep, wrist qvel), wrist_path or its compiled form."""
        if not isinstance(batch._contacts, WarpContactReduction):
            raise ValueError("The interval graph needs the Warp contact reduction")
        self.batch, self.reduction, self.wrist_path, self.graph = batch, batch._contacts, path, None
        n, device = batch.num_envs, str(batch.device)
        zeros = lambda *shape, dtype=float: wp.zeros(shape, dtype=dtype, device=device)
        self.path, self.velocity = zeros(SUBSTEPS, n, 14), zeros(n, 12)
        self.peak, self.load, self.deepest, self.failed = zeros(n * 12), zeros(n * 12), zeros(n * 3), zeros(n, dtype=wp.int32)
        self.touching, self.force, self.depth = zeros(n, 12), zeros(n, 12), zeros(n, 3)
        self.overflowed, self.bad = zeros(n, dtype=wp.int32), zeros(n, dtype=wp.int32)
        columns = lambda index: wp.array(index.reshape(-1).cpu().numpy(), dtype=wp.int32, device=device)
        self.qpos_columns, self.qvel_columns = columns(batch._wrist_qpos), columns(batch._wrist_qvel)
        self.path_t, self.velocity_t = wp.to_torch(self.path), wp.to_torch(self.velocity)
        self.results = tuple(wp.to_torch(x) for x in (self.touching, self.force, self.depth, self.bad, self.overflowed))
        self.overflow = wp.from_torch(batch._overflow.reshape(n, -1), dtype=wp.int32)

    def _record(self):
        batch, data = self.batch, self.batch.data
        n, contact = batch.num_envs, data.contact
        for total in (self.touching, self.force, self.depth, self.overflowed, self.bad):
            total.zero_()
        for i in range(SUBSTEPS):
            wp.launch(_place_wrists, n, [self.path, i, self.velocity, self.qpos_columns, self.qvel_columns], [data.qpos, data.qvel])
            batch.mjw.step(batch._model, data)
            batch.mjw.contact_force(batch._model, data, batch._contact_ids, False, batch._force)
            for part in (self.peak, self.load, self.deepest, self.failed):
                part.zero_()
            wp.launch(_reduce, contact.dist.shape[0], [
                data.nacon, contact.worldid, contact.geom, contact.dist, batch._force, self.reduction.side, self.reduction.region,
                self.reduction.object_geom, CONTACT_MAX_DISTANCE_M], [self.peak, self.load, self.deepest, self.failed])
            wp.launch(_gather, n, [self.load, self.peak, self.deepest, self.failed, self.overflow, CONTACT_MIN_REGION_LOAD_N],
                      [self.touching, self.force, self.depth, self.overflowed, self.bad])
        batch.mjw.kinematics(batch._model, data)

    def __call__(self, command):
        batch = self.batch
        positions, velocity = self.wrist_path(batch._previous_wrist, command.wrist_pose)
        self.path_t.copy_(positions)
        self.velocity_t.copy_(velocity)
        batch.ctrl[:, batch._actuator_ids] = command.finger_q
        if self.graph is None:
            with wp.ScopedCapture(device=str(batch.device), stream=batch._stream) as capture:
                self._record()
            self.graph = capture.graph
            batch.interval_captured = True
        wp.capture_launch(self.graph, stream=batch._stream)
        batch._previous_wrist.copy_(command.wrist_pose)
        touching, force, depth, bad, overflowed = self.results
        finite = torch.isfinite(batch.qpos).all(-1) & torch.isfinite(batch.qvel).all(-1)
        n = batch.num_envs
        return ContactSummary(touching.reshape(n, 2, 6) / SUBSTEPS, force.reshape(n, 2, 6).clone(), depth[:, 0].clone(), depth[:, 1].clone(),
                              depth[:, 2].clone(), ~finite | (bad != 0), overflowed != 0)


def wrist_path(start, goal):
    """The straight, constant-speed wrist motion of WarpBatch.step at the start of every substep, in MuJoCo's order (position, w, x, y, z)."""
    from .sim_batch import model_pose, quat_inverse, quat_multiply, rotation_quat, rotation_vector

    offset = goal[..., :3] - start[..., :3]
    delta = rotation_vector(quat_multiply(quat_inverse(start[..., 3:]), goal[..., 3:]))
    poses = []
    for i in range(SUBSTEPS):
        f = i / SUBSTEPS
        rotation = quat_multiply(start[..., 3:], rotation_quat(delta * f))
        poses.append(model_pose(torch.cat((start[..., :3] + f * offset, rotation), dim=-1)).flatten(1))
    return torch.stack(poses), (torch.cat((offset, delta), -1) / CONTROL_DT).flatten(1)
