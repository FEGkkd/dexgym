"""Measure actual Cube1 contact loads at each solved 2 ms physics substep."""

from contextlib import contextmanager
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
import warp as wp

from ...mdp import CONTACT_MAX_DISTANCE_M, CONTACT_MIN_REGION_LOAD_N
from ...physics.contract import HAND_REGIONS, SIDES, SUBSTEPS
from ...sim_batch import twist_with_rotation, world_pose
from ..contact_wrench import LastWarpSubstepWrench


_HAND = wp.constant(0)
_OTHER = wp.constant(12)
_REGION = wp.constant(18)
_NORMAL_LOAD = wp.constant(90)
_DIRECT_TORQUE = wp.constant(102)
_TANGENT_SPEED = wp.constant(108)
_WIDTH = 120


@wp.func
def _point_vel(velocity: wp.spatial_vector, lever: wp.vec3):
    return wp.vec3(velocity[3], velocity[4], velocity[5]) + wp.cross(
        wp.vec3(velocity[0], velocity[1], velocity[2]), lever,
    )


@wp.kernel
def _sum_object_wrenches(
    count: wp.array(dtype=wp.int32),
    worlds: wp.array(dtype=wp.int32),
    pairs: wp.array(dtype=wp.vec2i),
    positions: wp.array(dtype=wp.vec3),
    frames: wp.array(dtype=wp.mat33),
    distances: wp.array(dtype=wp.float32),
    addresses: wp.array2d(dtype=wp.int32),
    local_wrenches: wp.array(dtype=wp.spatial_vector),
    inertial_positions: wp.array2d(dtype=wp.vec3),
    body_velocities: wp.array2d(dtype=wp.spatial_vector),
    subtree_com: wp.array2d(dtype=wp.vec3),
    object_body: int,
    object_geoms: wp.array(dtype=wp.bool),
    geom_bodies: wp.array(dtype=wp.int32),
    body_roots: wp.array(dtype=wp.int32),
    hand_sides: wp.array(dtype=wp.int32),
    hand_regions: wp.array(dtype=wp.int32),
    load_max_distance: float,
    result: wp.array2d(dtype=wp.float32),
    invalid: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    if i >= count[0]:
        return
    world = worlds[i]
    a, b = pairs[i][0], pairs[i][1]
    if world < 0 or world >= result.shape[0] or a < 0 or b < 0 or a >= object_geoms.shape[0] or b >= object_geoms.shape[0]:
        return
    obj_a, obj_b = object_geoms[a], object_geoms[b]
    if obj_a == obj_b or addresses[i, 0] < 0:
        return
    other = b
    sign = -1.0
    if obj_b:
        other = a
        sign = 1.0
    frame = wp.transpose(frames[i])
    local = local_wrenches[i]
    force = (frame * wp.vec3(local[0], local[1], local[2])) * sign
    direct = (frame * wp.vec3(local[3], local[4], local[5])) * sign
    torque = wp.cross(positions[i] - inertial_positions[world, object_body], force) + direct
    depth = distances[i]
    finite = wp.isfinite(depth)
    for k in range(3):
        finite = finite and wp.isfinite(force[k]) and wp.isfinite(torque[k])
    if not finite:
        wp.atomic_max(invalid, world, 1)
        return
    side, region = hand_sides[other], hand_regions[other]
    base = int(_OTHER)
    if side >= 0:
        base = int(_HAND) + side * 6
    for k in range(3):
        wp.atomic_add(result, world, base + k, force[k])
        wp.atomic_add(result, world, base + k + 3, torque[k])
    if side >= 0:
        for k in range(3):
            wp.atomic_add(result, world, int(_DIRECT_TORQUE) + side * 3 + k, direct[k])
        if region >= 0:
            region_id = side * 6 + region
            base = int(_REGION) + region_id * 6
            for k in range(3):
                wp.atomic_add(result, world, base + k, force[k])
                wp.atomic_add(result, world, base + k + 3, torque[k])
            if depth <= load_max_distance and local[0] > 0.0:
                wp.atomic_add(result, world, int(_NORMAL_LOAD) + region_id, local[0])
                body_a, body_b = geom_bodies[a], geom_bodies[b]
                pos = positions[i]
                vel_a = _point_vel(body_velocities[world, body_a], pos - subtree_com[world, body_roots[body_a]])
                vel_b = _point_vel(body_velocities[world, body_b], pos - subtree_com[world, body_roots[body_b]])
                speed = frames[i] * (vel_b - vel_a)
                tangent = wp.length(wp.vec2(speed[1], speed[2]))
                if wp.isfinite(tangent):
                    wp.atomic_max(result, world, int(_TANGENT_SPEED) + region_id, tangent)
                else:
                    wp.atomic_max(invalid, world, 1)


@dataclass(frozen=True)
class SubstepWrench:
    """Batched pre-reset records. Moment components use the actual solver-stage COM."""

    hand_wrench_world: torch.Tensor
    other_wrench_world: torch.Tensor
    region_wrench_world: torch.Tensor
    region_normal_load_n: torch.Tensor
    hand_direct_torque_world_nm: torch.Tensor
    contact_tangent_speed_mps: torch.Tensor
    contact_mode: torch.Tensor
    object_pose_before: torch.Tensor
    object_pose_after: torch.Tensor
    object_twist_before: torch.Tensor
    object_twist_after: torch.Tensor
    object_com_world_m: torch.Tensor
    time_before_s: torch.Tensor
    elapsed_s: torch.Tensor
    dt_s: torch.Tensor
    physical_valid: torch.Tensor
    valid: torch.Tensor
    overflow: torch.Tensor
    solver_failure: torch.Tensor
    debug_contacts: tuple

    @property
    def substep_hand_impulse_world(self):
        impulse = self.hand_wrench_world * self.dt_s[..., None, None]
        return torch.where(self.valid[..., None, None], impulse, 0.)

    @property
    def interval_hand_impulse_world(self):
        return self.substep_hand_impulse_world.sum(dim=1)

    @property
    def interval_valid(self):
        return self.valid.all(dim=1)

    @property
    def interval_average_hand_wrench_world(self):
        duration = self.dt_s.sum(dim=1)
        mean = self.interval_hand_impulse_world / duration.clamp_min(torch.finfo(duration.dtype).tiny)[:, None, None]
        return torch.where(self.interval_valid[:, None, None], mean, 0.)

    @property
    def last_hand_wrench_world(self):
        return self.hand_wrench_world[:, -1]

    def wire_tensors(self):
        """Return stable leading-world tensors for replay, without variable debug rows."""
        data = {name: value for name, value in vars(self).items() if isinstance(value, torch.Tensor)}
        impulse = self.interval_hand_impulse_world
        return dict(data, linear_impulse_world_ns=impulse[..., :3], angular_impulse_world_nms=impulse[..., 3:],
                    interval_valid=self.interval_valid)


class SubstepWrenchCollector:
    """Read-only observer for one complete control interval, before any autoreset."""

    def __init__(self, physical, *, debug_worlds=()):
        self.physical = physical
        self.batch = batch = physical.batch
        self.device = physical.device
        self.model = batch.model
        self.object_body = batch.layout.object_body_id
        self.n = batch.num_envs
        self.dt = float(self.model.opt.timestep)
        if self.model.opt.integrator not in (mujoco.mjtIntegrator.mjINT_EULER, mujoco.mjtIntegrator.mjINT_IMPLICIT,
                                             mujoco.mjtIntegrator.mjINT_IMPLICITFAST):
            raise ValueError("Contact wrench chronology requires a supported single-stage MuJoCo integrator")
        debug_worlds = tuple(debug_worlds)
        if len(set(debug_worlds)) != len(debug_worlds) or any(not 0 <= i < self.n for i in debug_worlds):
            raise ValueError("Debug worlds must be unique, in-range lane IDs")
        self.debug_worlds = debug_worlds
        self._native = self.device.type == "cpu"
        self._has_sample = False
        self._dtype = torch.float64 if self._native else torch.float32
        if self._native:
            self._object_qpos = batch.layout.object_qpos
            self._object_qvel = batch.layout.object_qvel
        else:
            with batch.stream():
                self._object_qpos, self._object_qvel = batch._object_qpos, batch._object_qvel
                self._object_geoms = wp.from_torch(batch._object_geoms, dtype=wp.bool)
                self._geom_bodies = wp.array(self.model.geom_bodyid, dtype=wp.int32, device=str(self.device))
                self._body_roots = wp.array(self.model.body_rootid, dtype=wp.int32, device=str(self.device))
                reduce = batch._contacts
                self._side = getattr(reduce, "side", None)
                self._region = getattr(reduce, "region", None)
                if self._side is None:
                    self._side = wp.array(batch.layout.hand_side, dtype=wp.int32, device=str(self.device))
                    self._region = wp.array(batch.layout.hand_region, dtype=wp.int32, device=str(self.device))
                self._time = wp.to_torch(batch.data.time).reshape(-1)
                self._warp_com = wp.to_torch(batch.data.xipos)[:, self.object_body]
                self._debug_reader = LastWarpSubstepWrench(physical) if debug_worlds else None
                self._debug_indices = torch.as_tensor(debug_worlds, dtype=torch.long, device=self.device)

    def describe(self):
        return dict(
            backend="native" if self._native else "warp",
            physics_dt_s=self.dt, substeps=SUBSTEPS, hand_order=SIDES, region_order=HAND_REGIONS,
            pose="actual body-origin world XYZ (m), XYZW",
            twist="world linear velocity at body origin (m/s), world angular velocity (rad/s)",
            wrench="force acting on the object (N), moment about solver-stage inertial COM (N*m), world XYZ",
            other_wrench="object contacts whose collider is neither hand, including the floor if present",
            temporal_support="post solve, before endpoint re-kinematics, forward dynamics, and autoreset",
            contact_mode="0 no loaded region, 1 left, 2 right, 3 both; aggregate normal load > 0.05 N",
            tangent_speed="per-region max tangential relative speed of force-bearing contacts; 0 for no loaded contact",
            debug_worlds=self.debug_worlds,
        )

    @contextmanager
    def capture(self):
        """Attach to exactly one physical batch step. A zero-step context yields invalid masks."""
        if getattr(self.batch, "_wrench_substep_observer", None) is not None:
            raise RuntimeError("The physical batch already has an active substep observer")
        self._begin()
        self.batch._wrench_substep_observer = self
        try:
            yield self
        finally:
            del self.batch._wrench_substep_observer

    @torch.no_grad()
    def measure(self, actions, *, auto_reset=True):
        with self.capture():
            step = self.physical.step(actions, auto_reset=auto_reset)
        return step, self.result()

    def _begin(self):
        self._next = 0
        self._pending = False
        self._debug = []
        # Contiguous per-substep kernel destinations, transposed only for the
        # public layout. New storage per interval keeps prior replay records valid.
        def zeros(*shape, dtype=self._dtype):
            return torch.zeros((SUBSTEPS, self.n, *shape), dtype=dtype, device=self.device)

        self._force = zeros(_WIDTH)
        self._pose_start, self._pose_end = zeros(7), zeros(7)
        self._twist_start, self._twist_end = zeros(6), zeros(6)
        self._com = zeros(3)
        self._before, self._after = zeros(), zeros()
        self._overflow, self._solver_failure = zeros(dtype=torch.bool), zeros(dtype=torch.bool)
        self._wrench_fault = zeros(dtype=torch.int32)
        self._has_sample = True

    def _state(self):
        if self._native:
            data = self.batch.physics.data
            qpos = torch.from_numpy(np.stack([lane.qpos[self._object_qpos] for lane in data]))
            qvel = torch.from_numpy(np.stack([lane.qvel[self._object_qvel] for lane in data]))
            time = torch.tensor([lane.time for lane in data], dtype=self._dtype, device=self.device)
        else:
            qpos, qvel = self.batch.qpos[:, self._object_qpos], self.batch.qvel[:, self._object_qvel]
            time = self._time
        pose = world_pose(qpos)
        twist = twist_with_rotation(qvel, pose[..., 3:])
        return pose, twist, time

    def before_substep(self, slot):
        if self._pending or slot != self._next or slot >= SUBSTEPS:
            raise RuntimeError("Unexpected substep order. Use one capture context per physical control interval.")
        pose, twist, time = self._state()
        self._pose_start[slot].copy_(pose)
        self._twist_start[slot].copy_(twist)
        self._before[slot].copy_(time)
        self._pending = True

    def after_substep(self, slot, *, overflow=None, solver_failure=None):
        if not self._pending or self._next != slot:
            raise RuntimeError("Substep load sampled without its matching physical start")
        pose, twist, time = self._state()
        self._pose_end[slot].copy_(pose)
        self._twist_end[slot].copy_(twist)
        self._after[slot].copy_(time)
        if self._native:
            self._reduce_native(slot)
        else:
            self._overflow[slot].copy_(overflow)
            self._solver_failure[slot].copy_(solver_failure)
            self._reduce_warp(slot)
        self._next += 1
        self._pending = False

    def _reduce_native(self, slot):
        batch = self.batch
        layout = batch.layout
        local = np.empty(6, dtype=np.float64)
        output = self._force[slot].numpy()
        debug = []
        for lane, data in enumerate(batch.physics.data):
            center = data.xipos[self.object_body]
            self._com[slot, lane].copy_(torch.from_numpy(center))
            self._solver_failure[slot, lane] = bool(data.warning.number.any())
            for i, contact in enumerate(data.contact):
                a, b = map(int, contact.geom)
                object_a, object_b = a in layout.object_geom_ids, b in layout.object_geom_ids
                if object_a == object_b or a < 0 or b < 0 or contact.efc_address < 0:
                    continue
                mujoco.mj_contactForce(self.model, data, i, local)
                frame = contact.frame.reshape(3, 3)
                other, sign = (a, 1.) if object_b else (b, -1.)
                force = sign * (frame.T @ local[:3])
                direct = sign * (frame.T @ local[3:])
                torque = np.cross(contact.pos - center, force) + direct
                if not np.isfinite(np.r_[force, torque, contact.dist]).all():
                    self._wrench_fault[slot, lane] = 1
                    continue
                side, region = layout.hand_side[other], layout.hand_region[other]
                record_point = lane in self.debug_worlds
                loaded_region = side >= 0 and region >= 0 and contact.dist <= CONTACT_MAX_DISTANCE_M and local[0] > 0.
                if record_point or loaded_region:
                    bodies = self.model.geom_bodyid[[a, b]]
                    centers = data.subtree_com[self.model.body_rootid[bodies]]
                    velocity = data.cvel[bodies]
                    velocity_at_point = velocity[:, 3:] + np.cross(velocity[:, :3], contact.pos - centers)
                    relative = velocity_at_point[1] - velocity_at_point[0]
                wrench = np.r_[force, torque]
                base = _HAND + side * 6 if side >= 0 else _OTHER
                output[lane, base:base + 6] += wrench
                if side >= 0:
                    base = _DIRECT_TORQUE + side * 3
                    output[lane, base:base + 3] += direct
                    if region >= 0:
                        region_id = side * 6 + region
                        base = _REGION + region_id * 6
                        output[lane, base:base + 6] += wrench
                        if loaded_region:
                            output[lane, _NORMAL_LOAD + region_id] += local[0]
                            speed = np.linalg.norm(frame[1:] @ relative)
                            if np.isfinite(speed):
                                target = _TANGENT_SPEED + region_id
                                output[lane, target] = max(output[lane, target], speed)
                            else:
                                self._wrench_fault[slot, lane] = 1
                if record_point:
                    debug.append(dict(world=lane, geometry_pair=(a, b), hand_side=int(side), hand_region=int(region),
                                      point_world_m=contact.pos.copy(), frame_world_rows=frame.copy(),
                                      object_com_world_m=center.copy(), distance_m=float(contact.dist),
                                      relative_velocity_geom1_minus_geom0_world_mps=relative,
                                      geom_index_1_local_wrench_force_then_torque=local.copy(),
                                      force_on_object_world_n=force, direct_torque_world_nm=direct,
                                      total_torque_at_object_com_world_nm=torque))
        if self.debug_worlds:
            self._debug.append(tuple(debug))

    def _reduce_warp(self, slot):
        batch = self.batch
        data, contact = batch.data, batch.data.contact
        self._com[slot].copy_(self._warp_com)
        wp.launch(
            _sum_object_wrenches, dim=contact.dist.shape[0], stream=batch._stream,
            inputs=[data.nacon, contact.worldid, contact.geom, contact.pos, contact.frame, contact.dist,
                    contact.efc_address, batch._force, data.xipos, data.cvel, data.subtree_com, self.object_body,
                    self._object_geoms, self._geom_bodies, self._body_roots, self._side, self._region,
                    CONTACT_MAX_DISTANCE_M],
            outputs=[wp.from_torch(self._force[slot]), wp.from_torch(self._wrench_fault[slot])],
        )
        if self._debug_reader is not None:
            self._debug.append(self._debug_reader._read(self._debug_indices))

    def result(self):
        if not self._has_sample:
            raise RuntimeError("No control interval has been recorded")
        aggregate = self._force.transpose(0, 1)
        normal = aggregate[..., _NORMAL_LOAD:_DIRECT_TORQUE].unflatten(-1, (2, 6))
        mode = (normal > CONTACT_MIN_REGION_LOAD_N).any(dim=-1).to(torch.uint8)
        mode = mode[..., 0] + 2 * mode[..., 1]
        elapsed = self._after - self._before
        finite_state = torch.isfinite(torch.cat((self._pose_start, self._pose_end, self._twist_start, self._twist_end,
                                                self._com), dim=-1)).all(-1)
        clock_complete = torch.isfinite(elapsed) & ((elapsed - self.dt).abs() <= 1e-5)
        physical = clock_complete & finite_state & ~self._solver_failure & ~self._overflow
        valid = physical & self._wrench_fault.eq(0) & torch.isfinite(self._force).all(-1)
        nominal_dt = torch.where(clock_complete, self._after.new_full((), self.dt), 0.)
        return SubstepWrench(
            hand_wrench_world=aggregate[..., _HAND:_OTHER].unflatten(-1, (2, 6)),
            other_wrench_world=aggregate[..., _OTHER:_REGION],
            region_wrench_world=aggregate[..., _REGION:_NORMAL_LOAD].unflatten(-1, (2, 6, 6)),
            region_normal_load_n=normal,
            hand_direct_torque_world_nm=aggregate[..., _DIRECT_TORQUE:_TANGENT_SPEED].unflatten(-1, (2, 3)),
            contact_tangent_speed_mps=aggregate[..., _TANGENT_SPEED:].unflatten(-1, (2, 6)),
            contact_mode=mode, object_pose_before=self._pose_start.transpose(0, 1),
            object_pose_after=self._pose_end.transpose(0, 1), object_twist_before=self._twist_start.transpose(0, 1),
            object_twist_after=self._twist_end.transpose(0, 1), object_com_world_m=self._com.transpose(0, 1),
            time_before_s=self._before.transpose(0, 1), elapsed_s=elapsed.transpose(0, 1),
            dt_s=nominal_dt.transpose(0, 1), physical_valid=physical.transpose(0, 1), valid=valid.transpose(0, 1),
            overflow=self._overflow.transpose(0, 1), solver_failure=self._solver_failure.transpose(0, 1),
            debug_contacts=tuple(self._debug),
        )
