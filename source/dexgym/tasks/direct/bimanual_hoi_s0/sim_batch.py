"""Native validation and CUDA-resident stepping of the same hand-object model."""

from contextlib import contextmanager, nullcontext
from math import isfinite

import mujoco
import numpy as np
import torch
import warp as wp

from .capture_memory import enable_capture
from .domain import finger_geoms, pad_geoms, skin_geoms, spring_order
from .mdp import CONTACT_MAX_DISTANCE_M, CONTACT_MIN_REGION_LOAD_N, ContactSummary, TrackingState
from .physics.contract import InitialState, Layout
from .physics.native import NativePhysics
from .physics.wrist_control import CONTROL_DT, SUBSTEPS


def quat_inverse(q):
    return torch.cat((-q[..., :3], q[..., 3:]), dim=-1)


def quat_multiply(a, b):
    av, aw = a[..., :3], a[..., 3:]
    bv, bw = b[..., :3], b[..., 3:]
    return torch.cat((aw * bv + bw * av + torch.linalg.cross(av, bv), aw * bw - (av * bv).sum(-1, keepdim=True)), -1)


def quat_rotate(q, v):
    double_cross = 2 * torch.linalg.cross(q[..., :3], v)
    return v + q[..., 3:] * double_cross + torch.linalg.cross(q[..., :3], double_cross)


def rotation_vector(q):
    q = torch.where(q[..., 3:] < 0, -q, q)
    angle = 2 * torch.atan2(torch.linalg.vector_norm(q[..., :3], dim=-1, keepdim=True), q[..., 3:])
    return 2 * q[..., :3] / torch.sinc(angle / (2 * torch.pi))


def rotation_quat(vector):
    half_angle = .5 * torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    return torch.cat((.5 * torch.sinc(half_angle / torch.pi) * vector, half_angle.cos()), -1)


def model_pose(pose):
    return torch.cat((pose[..., :3], pose[..., 6:], pose[..., 3:6]), dim=-1)


def world_pose(pose):
    return torch.cat((pose[..., :3], pose[..., 4:], pose[..., 3:4]), dim=-1)


def twist_with_rotation(twist, rotation):
    return torch.cat((twist[..., :3], quat_rotate(rotation, twist[..., 3:])), -1)


def landmark_indices(layout):
    joints = layout.joint_ids.reshape(2, 5, 4)[:, :, [0, 2, 3]]
    return joints, layout.tip_ids


def hand_landmarks(palm, anchors, tips):
    digits = torch.cat((anchors, tips[..., None, :]), -2).flatten(-3, -2)
    return torch.cat((palm[..., None, :], digits), -2)


@wp.kernel
def _object_distances(mesh: wp.uint64, local: wp.array(dtype=wp.vec3), distances: wp.array(dtype=float)):
    i = wp.tid()
    point = local[i]
    query = wp.mesh_query_point_sign_winding_number(mesh, point, 1.0)
    if query.result:
        surface = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        distances[i] = query.sign * wp.length(point - surface)
    else:
        distances[i] = 1.0


@wp.kernel
def _reset_columns(target: wp.array2d(dtype=float), columns: wp.array(dtype=wp.int64),
                   values: wp.array2d(dtype=float), selected: wp.array(dtype=bool)):
    world, col = wp.tid()
    if selected[world]:
        target[world, wp.int32(columns[col])] = values[world, col]


class ObjectSurface:
    """Signed point-to-triangle distance against the registered visual mesh."""

    def __init__(self, model, layout, device, stream=None):
        self.device = torch.device(device)
        self.stream = stream
        wp.init()
        enable_capture(self.device)
        geom = layout.object_visual_geom_id
        mesh = int(model.geom_dataid[geom])
        vstart, fstart = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
        vertices = model.mesh_vert[vstart:vstart + model.mesh_vertnum[mesh]]
        from scipy.spatial.transform import Rotation
        vertices = Rotation.from_quat(model.geom_quat[geom], scalar_first=True).apply(vertices) + model.geom_pos[geom]
        faces = model.mesh_face[fstart:fstart + model.mesh_facenum[mesh]]
        self.bounds = np.stack((vertices.min(axis=0), vertices.max(axis=0)))
        self.mesh = wp.Mesh(points=wp.array(vertices, dtype=wp.vec3, device=str(device)),
                            indices=wp.array(faces.reshape(-1), dtype=wp.int32, device=str(device)),
                            support_winding_number=True)

    def signed_distances_local(self, points):
        query = points.reshape(-1, 3).float().contiguous()
        distance = torch.empty(len(query), device=self.device)
        wp.launch(_object_distances, len(query), [self.mesh.id, wp.from_torch(query, dtype=wp.vec3),
                  wp.from_torch(distance, dtype=wp.float32)], device=str(self.device), stream=self.stream)
        return distance.reshape(points.shape[:-1])

    def distances(self, points, pose):
        body_quat = quat_inverse(pose[:, None, None, 3:]).expand(*points.shape[:-1], 4)
        distance = self.signed_distances_local(quat_rotate(body_quat, points - pose[:, None, None, :3]))
        digits = distance[..., 1:].reshape(len(points), 2, 5, 4)
        nearest = digits.gather(-1, digits.abs().argmin(-1, keepdim=True)).squeeze(-1)
        return torch.cat((nearest, distance[..., :1]), -1)


class NativeBatch:
    """Adapter around the independent V1-A native control loop."""

    def __init__(self, model, num_envs):
        self.physics = NativePhysics(model, num_envs)
        self.layout = self.physics.layout
        self.device = torch.device("cpu")
        self.num_envs = num_envs
        self.model = model
        self.surface = ObjectSurface(model, self.layout, self.device)
        self.joint_anchors, self.tip_ids = landmark_indices(self.layout)

    def stream(self):
        return nullcontext()

    def set_domain(self, factors, finger_friction=None, joint_friction=None, finger_stiffness=None, motor_rad=None, skin=None, spring=None, pads=None, skin_time=None, block_com=None):
        """Apply one (friction, mass, stiffness, damping) factor set to the shared native model."""
        if not bool((factors == factors[:1]).all()):
            raise ValueError("Native worlds share one model and need identical domain factors")
        friction, mass, stiffness, damping = (float(x) for x in factors[0])
        if finger_stiffness is not None:
            stiffness = stiffness * finger_stiffness[0].numpy().repeat(4)
        model, layout = self.model, self.layout
        if not hasattr(self, "_domain_base"):
            self._domain_base = {name: getattr(model, name).copy() for name in (*_DOMAIN_FIELDS, "actuator_forcerange")}
        base = self._domain_base
        body, actuators, dofs = layout.object_body_id, np.asarray(layout.actuator_ids), np.asarray(layout.finger_qvel)
        model.geom_friction[:] = base["geom_friction"] * friction
        model.body_mass[body] = base["body_mass"][body] * mass
        model.body_inertia[body] = base["body_inertia"][body] * mass
        model.actuator_gainprm[actuators, 0] = base["actuator_gainprm"][actuators, 0] * stiffness
        model.actuator_biasprm[actuators, 1] = base["actuator_biasprm"][actuators, 1] * stiffness
        model.actuator_biasprm[actuators, 2] = base["actuator_biasprm"][actuators, 2] * damping
        model.dof_damping[dofs] = base["dof_damping"][dofs] * damping
        if finger_friction is not None:
            geoms, finger = (np.asarray(x) for x in finger_geoms(model))
            model.geom_friction[geoms] = base["geom_friction"][geoms] * finger_friction[0].numpy()[finger][:, None]
        if pads is not None:
            model.geom_friction[np.asarray(pad_geoms(model)), 1:] = pads[0].numpy()
        if skin is not None:
            geoms = np.asarray(skin_geoms(model))
            model.geom_solimp[geoms, 0], model.geom_solimp[geoms, 2] = (float(x) for x in skin[0])
        if skin_time is not None:
            model.geom_solref[np.asarray(skin_geoms(model)), 0] = float(skin_time[0])
        if block_com is not None:
            _require_movable_center(model, body)
            model.body_ipos[body] = base.setdefault("body_ipos", model.body_ipos.copy())[body] + block_com[0].numpy()
        if spring is not None:
            if "jnt_stiffness" not in base:
                base.update({name: getattr(model, name).copy() for name in ("jnt_stiffness", "qpos_spring")})
            joints = model.dof_jntid[dofs[spring_order()]]
            address = model.jnt_qposadr[joints]
            model.jnt_stiffness[joints] = base["jnt_stiffness"][joints] * spring[0][0].numpy()
            model.qpos_spring[address] = base["qpos_spring"][address] + spring[1][0].numpy()
        if joint_friction is not None:
            model.dof_frictionloss[dofs] = joint_friction[0].numpy() * model.actuator_gainprm[actuators, 0]
        if motor_rad is not None:
            torque = (model.actuator_gainprm[actuators, 0] * motor_rad.cpu().numpy())[:, None]
            model.actuator_forcerange[actuators] = np.clip(base["actuator_forcerange"][actuators], -torque, torque)

    def set_block_edges(self, edges_mm, largest_mm=0.):
        """Change of the block's (short, long) edges in mm; the collision bounds fit a block larger by largest_mm."""
        if not bool((edges_mm == edges_mm[:1]).all()):
            raise ValueError("Native worlds share one model and need one block size")
        geom = self.layout.object_geom_id
        if not hasattr(self, "_block_base"):
            self._block_base = self.model.geom_size[geom].copy()
            if largest_mm > 0.:
                half = self._block_base + .0005 * largest_mm
                self.model.geom_aabb[geom, 3:] = half
                self.model.geom_rbound[geom] = np.linalg.norm(half)
                body = self.layout.object_body_id
                nodes = slice(self.model.body_bvhadr[body], self.model.body_bvhadr[body] + self.model.body_bvhnum[body])
                self.model.bvh_aabb[nodes, 3:] += .0005 * largest_mm
        short, long = (float(x) * .0005 for x in edges_mm[0])
        self.model.geom_size[geom] = self._block_base + np.array((short, short, long))

    def gravity(self):
        return torch.as_tensor(self.model.opt.gravity, dtype=torch.float32).expand(self.num_envs, 3)

    def set_gravity(self, scale):
        self.model.opt.gravity[:] = (0., 0., -9.81 * scale)

    def state(self):
        raw = self.physics.read_state()
        tensor = lambda values: torch.as_tensor(values, dtype=torch.float32)
        palm = tensor(np.stack([d.xpos[self.layout.wrist_ids] for d in self.physics.data]))
        anchors = tensor(np.stack([d.xanchor[self.joint_anchors] for d in self.physics.data]))
        points = hand_landmarks(palm, anchors, tensor(raw.fingertip_position))
        pose = tensor(raw.object_pose)
        return TrackingState(tensor(raw.finger_q), tensor(raw.finger_qd), tensor(raw.wrist_pose), tensor(raw.wrist_twist),
                             pose, tensor(raw.object_twist), points, self.surface.distances(points, pose))

    def reset(self, mask, q, qd, wrist, wrist_twist, obj, object_twist):
        indices = mask.nonzero().flatten()
        parts = [x[indices].numpy() for x in (q, qd, wrist, wrist_twist, obj, object_twist)]
        initial = InitialState(finger_q=parts[0], finger_qd=parts[1], wrist_pose=parts[2], wrist_twist=parts[3],
                               object_pose=parts[4], object_twist=parts[5])
        self.physics.reset(indices.numpy(), initial)

    def step(self, command):
        n = self.num_envs
        self.physics.set_finger_targets(command.finger_q.numpy())
        self.physics.set_wrist_targets(command.wrist_pose.numpy())
        self.physics.step_control(substep_observer=getattr(self, "_wrench_substep_observer", None))
        fraction = torch.zeros(n, 2, 6)
        force = torch.zeros_like(fraction)
        substep_depth = torch.zeros(n, SUBSTEPS, 3)
        fault = torch.zeros(n, dtype=torch.bool)
        for tick, substep in enumerate(self.physics.read_contacts().substeps):
            load = torch.zeros_like(fraction)
            depth = substep_depth[:, tick]
            for world, contacts in enumerate(substep):
                for hit in contacts:
                    if not isfinite(hit.distance) or (hit.normal_force is not None and not isfinite(hit.normal_force)):
                        fault[world] = True
                        continue
                    if hit.object_geom is not None and hit.hand_side is not None:
                        category = 0
                        if (hit.hand_region is not None and hit.distance <= CONTACT_MAX_DISTANCE_M
                                and hit.normal_force is not None and hit.normal_force > 0.):
                            index = (world, hit.hand_side, hit.hand_region)
                            force[index] = max(force[index], hit.normal_force)
                            load[index] += hit.normal_force
                    elif hit.category in ("left_self", "right_self", "within_hand"):
                        category = 1
                    elif hit.category == "hand_hand":
                        category = 2
                    else:
                        continue
                    depth[world, category] = max(depth[world, category], -hit.distance)
            fraction += load > CONTACT_MIN_REGION_LOAD_N
        self.penetration_substep_m = substep_depth
        depth = substep_depth.amax(dim=1)
        flag = torch.zeros(n, dtype=torch.bool)
        return ContactSummary(fraction / SUBSTEPS, force, depth[:, 0], depth[:, 1], depth[:, 2], fault, flag)


def _require_movable_center(model, body):
    if model.body_simple[body]:
        raise ValueError("DEXGYM_BLOCK_COM needs the scene compiled by build_assets.with_movable_center")


_DOMAIN_FIELDS = ("geom_friction", "body_mass", "body_inertia", "actuator_gainprm", "actuator_biasprm", "dof_damping")


class WarpBatch:
    """Device-local MuJoCo state, controller, substep contact reduction and masked resets."""

    def __init__(self, model, num_envs, device, *, contacts_per_world=128, constraints_per_world=512,
                 capture_physics=True):
        import mujoco_warp as mjw

        self.mjw = mjw
        self.device = torch.device(device)
        self.model = model
        self.layout = Layout(model)
        self.num_envs = num_envs
        self.contacts_per_world = contacts_per_world
        self.constraints_per_world = constraints_per_world
        self.capture_physics = capture_physics
        self._solve_graph = None
        self._warmed_solver = False
        self.interval = None  # fused_step.py: the whole control interval as one graph
        self.interval_captured = False
        wp.init()
        enable_capture(self.device)
        self._stream = wp.Stream(str(self.device))
        self._torch_stream = wp.stream_to_torch(self._stream)
        with self.stream():
            self._model = mjw.put_model(model)
            self.data = mjw.make_data(model, nworld=num_envs, nconmax=contacts_per_world, njmax=constraints_per_world)
            self.qpos = wp.to_torch(self.data.qpos)
            self.qvel = wp.to_torch(self.data.qvel)
            self.ctrl = wp.to_torch(self.data.ctrl)
            self.training_object_wrench = wp.to_torch(self.data.xfrc_applied)[:, self.layout.object_body_id]
            self.xpos = wp.to_torch(self.data.xpos)
            self.anchors = wp.to_torch(self.data.xanchor)
            self.sites = wp.to_torch(self.data.site_xpos)
            self._gravity = wp.to_torch(self._model.opt.gravity)
            self._previous_wrist = torch.empty(num_envs, 2, 7, device=self.device)
            self.surface = ObjectSurface(model, self.layout, self.device, self._stream)

            index = lambda values: torch.as_tensor(values, dtype=torch.long, device=self.device)
            for name in ("wrist_qpos", "wrist_qvel", "finger_qpos", "finger_qvel", "object_qpos", "object_qvel",
                         "actuator_ids", "hand_side", "hand_region", "wrist_ids"):
                setattr(self, "_" + name, index(getattr(self.layout, name)))
            self._joint_anchors, self._tip_ids = map(index, landmark_indices(self.layout))
            self._object_geoms = torch.zeros(model.ngeom, dtype=torch.bool, device=self.device)
            self._object_geoms[index(sorted(self.layout.object_geom_ids))] = True
            contact = self.data.contact
            capacity = len(contact.dist)
            self._contact_ids = wp.array(np.arange(capacity, dtype=np.int32), dtype=wp.int32, device=str(self.device))
            self._contact_index = index(np.arange(capacity))
            self._force = wp.zeros(capacity, dtype=wp.spatial_vector, device=str(self.device))
            self._normal_force = wp.to_torch(self._force)[:, 0]
            self._pairs = wp.to_torch(contact.geom)
            self._world = wp.to_torch(contact.worldid)
            self._dist = wp.to_torch(contact.dist)
            self._nacon = wp.to_torch(self.data.nacon)
            self._overflow = wp.to_torch(self.data.overflow)

    @contextmanager
    def stream(self):
        caller = torch.cuda.current_stream(self.device)
        self._torch_stream.wait_stream(caller)
        with wp.ScopedDevice(str(self.device)), wp.ScopedStream(self._stream), torch.cuda.stream(self._torch_stream):
            yield
        caller.wait_stream(self._torch_stream)

    def gravity(self):
        return self._gravity.reshape(-1, 3).expand(self.num_envs, 3)

    def set_domain(self, factors, finger_friction=None, joint_friction=None, finger_stiffness=None, motor_rad=None, skin=None, spring=None, pads=None, skin_time=None, block_com=None):
        """Per-world (friction, mass, stiffness, damping) factors on world-batched model fields; optionally another friction factor
        for every finger, (worlds, 10), dry friction of the finger joints as the command error in rad that moves them, (worlds, 40),
        a stiffness factor for every finger, (worlds, 10), and the command error in rad at which a finger motor reaches its limit, (40,);
        and the impedance at the surface and the depth in m of the fingers' skin, (worlds, 2),
        and factors on the slopes and shifts in rad of the rest angles of the 12 glove springs, two times (worlds, 12);
        and the fingers' resistance to turning and rolling in m, (worlds, 2);
        and the contact time constant of the pads in s, (worlds,);
        and the object's center of mass in its own frame in m, (worlds, 3)."""
        if not hasattr(self, "_domain"):
            if self._solve_graph is not None or self.interval_captured:
                raise RuntimeError("Enable domain randomization before the physics graph is captured")
            self._domain = {}
            for name in _DOMAIN_FIELDS + (() if joint_friction is None else ("dof_frictionloss",)) + (
                    () if motor_rad is None else ("actuator_forcerange",)) + (() if skin is None else ("geom_solimp",)) + (() if skin_time is None else ("geom_solref",)) + (() if block_com is None else ("body_ipos",)) + (() if spring is None else ("jnt_stiffness", "qpos_spring")):
                array = getattr(self._model, name)
                single = wp.to_torch(array)
                if single.shape[0] != 1:
                    raise ValueError(f"{name} is already world-batched")
                batched = single.expand(self.num_envs, *single.shape[1:]).contiguous()
                setattr(self._model, name, wp.from_torch(batched, dtype=array.dtype))
                self._domain[name] = (batched, single[0].clone())
            layout = self.layout
            if block_com is not None:
                _require_movable_center(self.model, layout.object_body_id)
            self._domain_ids = (layout.object_body_id, self._actuator_ids, self._finger_qvel)
        body, actuators, dofs = self._domain_ids
        friction, mass, stiffness, damping = (factors[:, i] for i in range(4))
        stiffness = stiffness[:, None]
        if finger_stiffness is not None:
            stiffness = stiffness * finger_stiffness.repeat_interleave(4, dim=-1)
        field = lambda name: self._domain[name]
        tensor, base = field("geom_friction")
        tensor.copy_(base * friction[:, None, None])
        tensor, base = field("body_mass")
        tensor[:, body] = base[body] * mass
        tensor, base = field("body_inertia")
        tensor[:, body] = base[body] * mass[:, None]
        tensor, base = field("actuator_gainprm")
        tensor[:, actuators, 0] = base[actuators, 0] * stiffness
        tensor, base = field("actuator_biasprm")
        tensor[:, actuators, 1] = base[actuators, 1] * stiffness
        tensor[:, actuators, 2] = base[actuators, 2] * damping[:, None]
        tensor, base = field("dof_damping")
        tensor[:, dofs] = base[dofs] * damping[:, None]
        if finger_friction is not None:
            if not hasattr(self, "_finger_geoms"):
                self._finger_geoms = tuple(torch.as_tensor(x, dtype=torch.long, device=self.device) for x in finger_geoms(self.model))
            geoms, finger = self._finger_geoms
            tensor, base = field("geom_friction")
            tensor[:, geoms] = base[geoms] * finger_friction[:, finger, None]
        self._pads = pads
        if pads is not None:
            if not hasattr(self, "_pad_geoms"):
                self._pad_geoms = torch.as_tensor(pad_geoms(self.model), dtype=torch.long, device=self.device)
            field("geom_friction")[0][:, self._pad_geoms, 1:] = pads[:, None]
        if skin is not None:
            geoms = self._skin_ids()
            field("geom_solimp")[0][:, geoms[:, None], torch.tensor((0, 2), device=self.device)] = skin[:, None].expand(-1, len(geoms), -1)
        if skin_time is not None:
            field("geom_solref")[0][:, self._skin_ids(), 0] = skin_time[:, None]
        if block_com is not None:
            tensor, base = field("body_ipos")
            tensor[:, body] = base[body] + block_com
        if spring is not None:
            if not hasattr(self, "_spring_joints"):
                qvel = np.asarray(self.layout.finger_qvel)
                joints = self.model.dof_jntid[qvel[spring_order()]]
                self._spring_joints = tuple(torch.as_tensor(np.asarray(x), dtype=torch.long, device=self.device)
                                            for x in (joints, self.model.jnt_qposadr[joints]))
            joints, address = self._spring_joints
            tensor, base = field("jnt_stiffness")
            tensor[:, joints] = base[joints] * spring[0]
            tensor, base = field("qpos_spring")
            tensor[:, address] = base[address] + spring[1]
        if joint_friction is not None:
            tensor, _ = field("dof_frictionloss")
            tensor[:, dofs] = joint_friction * field("actuator_gainprm")[0][:, actuators, 0]
        if motor_rad is not None:
            tensor, base = field("actuator_forcerange")
            torque = (field("actuator_gainprm")[0][:, actuators, 0] * motor_rad)[..., None]
            tensor[:, actuators] = torch.minimum(torch.maximum(base[actuators][None], -torque), torque)

    def _skin_ids(self):
        if not hasattr(self, "_skin_geoms"):
            self._skin_geoms = torch.as_tensor(skin_geoms(self.model), dtype=torch.long, device=self.device)
        return self._skin_geoms

    def set_finger_friction(self, factors):
        """Another friction factor for every finger, (worlds, 10), between two controls; set_domain comes first."""
        geoms, finger = self._finger_geoms
        tensor, base = self._domain["geom_friction"]
        tensor[:, geoms, :1] = base[geoms, :1] * factors[:, finger, None]
        if self._pads is None:
            tensor[:, geoms, 1:] = base[geoms, 1:] * factors[:, finger, None]

    def set_block_edges(self, edges_mm, largest_mm=0.):
        """Per-world change of the block's (short, long) edges in mm. All worlds share the collision bounds: those of a block larger by largest_mm."""
        geom = self.layout.object_geom_id
        if not hasattr(self, "_block_size"):
            if self._solve_graph is not None or self.interval_captured:
                raise RuntimeError("Enable block sizes before the physics graph is captured")
            array = self._model.geom_size
            single = wp.to_torch(array)
            if single.shape[0] != 1:
                raise ValueError("geom_size is already world-batched")
            batched = single.expand(self.num_envs, *single.shape[1:]).contiguous()
            self._model.geom_size = wp.from_torch(batched, dtype=array.dtype)
            self._block_size = (batched, single[0, geom].clone())
            if largest_mm > 0.:
                half = single[0, geom] + .0005 * largest_mm
                bound, box = wp.to_torch(self._model.geom_rbound), wp.to_torch(self._model.geom_aabb)
                if bound.shape[0] != 1 or box.shape[0] != 1:
                    raise ValueError("The collision bounds are already world-batched")
                bound[0, geom] = half.norm()
                box[0, geom, 1] = half
        batched, base = self._block_size
        batched[:, geom] = base + .0005 * edges_mm[:, [0, 0, 1]].to(batched.dtype)

    def set_gravity(self, scale):
        self._gravity[..., 2] = -9.81 * scale

    def state(self):
        wrist = world_pose(self.qpos[:, self._wrist_qpos])
        obj = world_pose(self.qpos[:, self._object_qpos])
        points = hand_landmarks(self.xpos[:, self._wrist_ids], self.anchors[:, self._joint_anchors], self.sites[:, self._tip_ids])
        return TrackingState(self.qpos[:, self._finger_qpos], self.qvel[:, self._finger_qvel], wrist,
                             twist_with_rotation(self.qvel[:, self._wrist_qvel], wrist[..., 3:]), obj,
                             twist_with_rotation(self.qvel[:, self._object_qvel], obj[..., 3:]), points,
                             self.surface.distances(points, obj))

    def reset(self, mask, q, qd, wrist, wrist_twist, obj, object_twist):
        """Only this boundary writes free object qpos/qvel."""
        mask = mask.contiguous()
        reset_mask = wp.from_torch(mask, dtype=wp.bool)
        self.mjw.reset_data(self._model, self.data, reset=reset_mask)
        for array, columns, values in (
            (self.qpos, self._finger_qpos, q), (self.qvel, self._finger_qvel, qd), (self.ctrl, self._actuator_ids, q),
            (self.qpos, self._wrist_qpos, model_pose(wrist)),
            (self.qvel, self._wrist_qvel, twist_with_rotation(wrist_twist, quat_inverse(wrist[..., 3:]))),
            (self.qpos, self._object_qpos, model_pose(obj)),
            (self.qvel, self._object_qvel, twist_with_rotation(object_twist, quat_inverse(obj[..., 3:]))),
        ):
            flat = values.reshape(len(mask), -1).contiguous()
            wp.launch(_reset_columns, dim=flat.shape, inputs=[wp.from_torch(array),
                      wp.from_torch(columns.reshape(-1).contiguous()), wp.from_torch(flat), reset_mask], device=str(self.device))
        self._previous_wrist.copy_(torch.where(mask[:, None, None], wrist, self._previous_wrist))
        self.mjw.kinematics(self._model, self.data)

    def _contacts(self):
        n = self.num_envs
        self.mjw.contact_force(self._model, self.data, self._contact_ids, False, self._force)
        world = self._world.long()
        pair = self._pairs.long()
        valid = (self._contact_index < self._nacon.reshape(-1)[0]) & (world >= 0) & (world < n) & (pair >= 0).all(-1)
        a, b = pair.clamp(0, len(self._hand_side) - 1).T
        side_a, side_b = self._hand_side[a], self._hand_side[b]
        region_a, region_b = self._hand_region[a], self._hand_region[b]
        object_a, object_b = self._object_geoms[a], self._object_geoms[b]
        hand_object = ((object_a & (side_b >= 0)) | (object_b & (side_a >= 0))) & valid
        hand_hand = (side_a >= 0) & (side_b >= 0) & valid
        side = torch.where(object_a, side_b, side_a)
        region = torch.where(object_a, region_b, region_a)
        slots = torch.where(hand_object & (region >= 0), world * 12 + side * 6 + region, n * 12)
        zero = torch.zeros_like(self._dist)
        force = torch.nan_to_num(self._normal_force, nan=0., posinf=0., neginf=0.).clamp_min(0.)
        force = torch.where(hand_object & (self._dist <= CONTACT_MAX_DISTANCE_M), force, zero)
        peak = torch.zeros(n * 12 + 1, device=self.device).scatter_reduce_(0, slots, force, reduce="amax")[:-1]
        load = torch.zeros(n * 12 + 1, device=self.device).scatter_add_(0, slots, force)[:-1]
        category = (side_a != side_b).long() + 1
        target = torch.where(hand_object, world * 3, torch.where(hand_hand, world * 3 + category, n * 3))
        overlap = torch.where(hand_object | hand_hand, -self._dist, zero).clamp_min(0.)
        depth = torch.zeros(n * 3 + 1, device=self.device).scatter_reduce_(0, target, overlap, reduce="amax")[:-1]
        nonfinite = valid & ~(torch.isfinite(self._dist) & torch.isfinite(self._normal_force))
        bad = torch.zeros(n + 1, dtype=torch.int32, device=self.device).scatter_reduce_(
            0, torch.where(valid, world, n), nonfinite.to(torch.int32), reduce="amax")[:-1]
        return (peak.reshape(n, 2, 6), load.reshape(n, 2, 6), depth.reshape(n, 3),
                (self._overflow.reshape(n, -1) != 0).any(-1), bad.bool())

    def _solve(self):
        # With an interval graph only the first interval passes here: a graph of its own would hold its memory for nothing.
        if not self.capture_physics or not self._warmed_solver or (self.interval is not None and not self.interval_captured):
            self.mjw.step(self._model, self.data)
            self._warmed_solver = True
            return
        if self._solve_graph is None:
            # Capture the actual solver and its convergence loop against stable device buffers.
            with wp.ScopedCapture(device=str(self.device), stream=self._stream) as capture:
                self.mjw.step(self._model, self.data)
            self._solve_graph = capture.graph
        wp.capture_launch(self._solve_graph, stream=self._stream)

    def step(self, command):
        if self.interval is not None and self._warmed_solver and getattr(self, "_wrench_substep_observer", None) is None:
            return self.interval(command)
        n = self.num_envs
        start = self._previous_wrist
        goal = command.wrist_pose
        offset = goal[..., :3] - start[..., :3]
        delta = rotation_vector(quat_multiply(quat_inverse(start[..., 3:]), goal[..., 3:]))
        velocities = torch.cat((offset, delta), -1) / CONTROL_DT
        self.ctrl[:, self._actuator_ids] = command.finger_q
        fraction = torch.zeros(n, 2, 6, device=self.device)
        force = torch.zeros_like(fraction)
        depth = torch.zeros(n, 3, device=self.device)
        overflow = torch.zeros(n, dtype=torch.bool, device=self.device)
        contact_fault = torch.zeros_like(overflow)
        observer = getattr(self, "_wrench_substep_observer", None)
        for i in range(SUBSTEPS):
            f = i / SUBSTEPS
            rotation = quat_multiply(start[..., 3:], rotation_quat(delta * f))
            self.qpos[:, self._wrist_qpos] = model_pose(torch.cat((start[..., :3] + f * offset, rotation), dim=-1))
            self.qvel[:, self._wrist_qvel] = velocities
            if observer is not None:
                observer.before_substep(i)
            self._solve()
            peak, load, penetration, full, bad = self._contacts()
            if observer is not None:
                observer.after_substep(i, overflow=full, solver_failure=bad)
            fraction += load > CONTACT_MIN_REGION_LOAD_N
            force = torch.maximum(force, peak)
            depth = torch.maximum(depth, penetration)
            overflow |= full
            contact_fault |= bad
        self._previous_wrist.copy_(goal)
        self.mjw.kinematics(self._model, self.data)
        finite = torch.isfinite(self.qpos).all(-1) & torch.isfinite(self.qvel).all(-1)
        return ContactSummary(fraction / SUBSTEPS, force, depth[:, 0], depth[:, 1], depth[:, 2],
                              ~finite | contact_fault, overflow)
