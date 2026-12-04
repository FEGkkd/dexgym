"""Shared backend contract for the floating-hand physics scene."""

from dataclasses import dataclass

import mujoco
import numpy as np

from ..assets.build_assets import ACTUATOR_BINDINGS
from ..assets.object_assets import load_object_asset

from .wrist_control import (
    CONTROL_DT,
    PHYSICS_DT,
    SUBSTEPS,
    WristTrajectory,
    normalise_pose,
    twist_from_mujoco,
    twist_to_mujoco,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)


FINGERS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
SIDES = ("left", "right")
HAND_REGIONS = ("thumb", "index", "middle", "ring", "pinky", "palm")
NUM_FINGER_COMMANDS = 40


def _joint_columns(joints, address, size):
    return np.asarray([np.arange(int(getattr(joint, address).item()), int(getattr(joint, address).item()) + size)
                       for joint in joints])


class Layout:
    """Validate and freeze the canonical SDK-name-to-model mapping."""

    def __init__(self, model, object_asset=None):
        self.model = model
        self.object_asset = object_asset
        if (model.nq, model.nv, model.nu, model.njnt) != (61, 58, NUM_FINGER_COMMANDS, 43):
            raise ValueError("Expected exactly 40 driven finger hinges and three free joints")
        if not np.isclose(model.opt.timestep, PHYSICS_DT, rtol=0.0, atol=1e-12):
            raise ValueError("Expected the V1-A 2 ms physics timestep")
        if not np.allclose(model.opt.gravity, [0, 0, -9.81], rtol=0.0, atol=1e-9):
            raise ValueError("Expected V1-A world gravity (0, 0, -9.81) m/s²")
        self.actuator_names = tuple(actuator for _, _, _, _, actuator in ACTUATOR_BINDINGS)
        self.canonical_names = tuple(
            f"{side}_{finger}_{joint}" for side in SIDES for finger in FINGERS for joint in range(4)
        )
        self.actuator_ids = np.asarray([model.actuator(name).id for name in self.actuator_names])
        self.joint_ids = model.actuator_trnid[self.actuator_ids, 0].copy()
        if (len(set(self.joint_ids)) != NUM_FINGER_COMMANDS
                or not np.all(model.actuator_trntype[self.actuator_ids] == mujoco.mjtTrn.mjTRN_JOINT)
                or not np.all(model.jnt_type[self.joint_ids] == mujoco.mjtJoint.mjJNT_HINGE)
                or [model.joint(int(joint)).name for joint in self.joint_ids]
                != [joint for _, _, _, joint, _ in ACTUATOR_BINDINGS]):
            raise ValueError("Every SDK channel must identify its corresponding distinct named finger hinge")
        self.finger_qpos = model.jnt_qposadr[self.joint_ids].copy()
        self.finger_qvel = model.jnt_dofadr[self.joint_ids].copy()
        self.wrist_ids = np.asarray([model.body(f"{side}_wrist").id for side in SIDES])
        names = load_object_asset("cube1") if object_asset is None else object_asset
        self.object_body_id = model.body(names.body_name).id
        self.object_geom_id = model.geom(names.primary_collision_geom_name).id
        self.object_visual_geom_id = model.geom(names.visual_geom_name).id
        object_colliders = (model.geom_bodyid == self.object_body_id) & (
            (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        )
        self.object_geom_ids = frozenset(map(int, np.flatnonzero(object_colliders)))
        if self.object_geom_id not in self.object_geom_ids:
            raise ValueError("The primary object collider is not active on the free object body")
        if (model.geom_bodyid[self.object_visual_geom_id] != self.object_body_id
                or self.object_visual_geom_id in self.object_geom_ids):
            raise ValueError("The visual object geom must be collision-disabled on the free object body")
        if object_asset is not None and len(self.object_geom_ids) != object_asset.collision_geom_count:
            raise ValueError("The compiled object collider count differs from the selected asset")
        self._object_category = "cube" if len(self.object_geom_ids) == 1 and names.asset_id == "cube1" else "object"
        self.palm_geom_ids = np.asarray([model.geom(f"{side[0]}_palm_collision").id for side in SIDES])
        self.tip_ids = np.asarray([[model.site(f"{side[0]}_{finger}_tip").id for finger in FINGERS] for side in SIDES])
        roots = [model.joint(f"{side}_wrist_free") for side in SIDES] + [model.joint(names.free_joint_name)]
        if any(joint.type.item() != mujoco.mjtJoint.mjJNT_FREE for joint in roots):
            raise ValueError("Wrists and the object must be free bodies")
        if [model.jnt_bodyid[joint.id] for joint in roots] != [*self.wrist_ids, self.object_body_id]:
            raise ValueError("A free joint is attached to the wrong scene body")
        self.wrist_qpos = _joint_columns(roots[:2], "qposadr", 7)
        self.wrist_qvel = _joint_columns(roots[:2], "dofadr", 6)
        self.object_joint_id = roots[2].id
        self.object_qpos = _joint_columns(roots[2:], "qposadr", 7)[0]
        self.object_qvel = _joint_columns(roots[2:], "dofadr", 6)[0]
        if np.any(model.dof_armature[self.object_qvel] != 0):
            raise ValueError("The object must not have a virtual drive inertia")
        self.cube_body_id = self.object_body_id
        self.cube_geom_id = self.object_geom_id
        self.cube_geom_ids = self.object_geom_ids
        self.cube_qpos = self.object_qpos
        self.cube_qvel = self.object_qvel
        finger_range = model.jnt_range[self.joint_ids]
        if not np.all(model.jnt_limited[self.joint_ids]):
            raise ValueError("Every hand joint must have a physical joint limit")
        ctrl_range = model.actuator_ctrlrange[self.actuator_ids]
        self.lower = np.maximum(finger_range[:, 0], ctrl_range[:, 0])
        self.upper = np.minimum(finger_range[:, 1], ctrl_range[:, 1])
        if np.any(self.lower > self.upper):
            raise ValueError("Joint and position command ranges do not overlap")
        self._body_side = np.full(model.nbody, -1, dtype=int)
        self._body_side[self.wrist_ids] = np.arange(len(SIDES))
        body_region = np.full(model.nbody, -1, dtype=int)
        body_region[self.wrist_ids] = HAND_REGIONS.index("palm")
        digits = model.jnt_bodyid[self.joint_ids[::4]]
        body_region[digits] = np.tile(np.arange(len(FINGERS)), len(SIDES))
        for body in range(1, model.nbody):
            if self._body_side[body] < 0:
                self._body_side[body] = self._body_side[model.body_parentid[body]]
            if body_region[body] < 0:
                body_region[body] = body_region[model.body_parentid[body]]
        if not np.array_equal(self._body_side[model.jnt_bodyid[self.joint_ids]], np.repeat([0, 1], 20)):
            raise ValueError("A canonical actuator drives the wrong hand")
        if not np.array_equal(self._body_side[model.site_bodyid[self.tip_ids]], np.repeat([[0], [1]], 5, axis=1)):
            raise ValueError("Fingertip sites must belong to the named side")
        self._geom_body = model.geom_bodyid.copy()
        self.hand_side = self._body_side[self._geom_body]
        self.hand_region = body_region[self._geom_body]
        self._geom_names = tuple(model.geom(geom).name or f"geom_{geom}" for geom in range(model.ngeom))
        self._body_names = tuple(model.body(body).name or f"body_{body}" for body in range(model.nbody))

    def manifest(self):
        """Describe the named, compiled channels and transforms without relying on implicit order."""
        model = self.model
        joints = [
            dict(canonical_name=name, sdk_name=self.actuator_names[i], mjcf_joint=model.joint(joint).name,
                 joint_id=int(joint), actuator_id=int(actuator), qpos_index=int(self.finger_qpos[i]),
                 qvel_index=int(self.finger_qvel[i]), local_joint_axis=model.jnt_axis[joint].tolist(),
                 joint_range_rad=model.jnt_range[joint].tolist(),
                 command_range_rad=[float(self.lower[i]), float(self.upper[i])])
            for i, (name, joint, actuator) in enumerate(
                zip(self.canonical_names, self.joint_ids, self.actuator_ids, strict=True)
            )
        ]
        return dict(
            joints=joints,
            wrists=[dict(side=side, body_id=int(body), palm_frame=f"{side}_wrist body frame",
                         fingertip_sites=[dict(name=model.site(site).name, id=int(site)) for site in sites])
                    for side, body, sites in zip(SIDES, self.wrist_ids, self.tip_ids, strict=True)],
            cube=dict(body_id=self.cube_body_id, collision_geom_id=self.cube_geom_id,
                      visual_geom_id=self.object_visual_geom_id),
            object=dict(asset_id=None if self.object_asset is None else self.object_asset.asset_id,
                        body_id=self.object_body_id, free_joint_id=self.object_joint_id,
                        collision_geom_ids=sorted(self.object_geom_ids), visual_geom_id=self.object_visual_geom_id),
            hand_regions=HAND_REGIONS,
            pose="world XYZ in m, world orientation XYZW",
            twist="world XYZ in m/s then world angular XYZ in rad/s",
            joint="right-hand rule about each named local joint axis, rad and rad/s",
            mujoco_free_joint="world XYZ then WXYZ; world linear velocity then body-local angular velocity",
            physics_dt_s=PHYSICS_DT, control_dt_s=CONTROL_DT, substeps=SUBSTEPS,
        )

    def contact(self, geometries, position, frame, distance, friction, force):
        a, b = map(int, geometries)
        bodies = self._geom_body[[a, b]]
        sa, sb = self._body_side[bodies]
        hand_side, hand_region, object_geom = None, None, None
        if a in self.object_geom_ids or b in self.object_geom_ids:
            object_geom, other = (a, b) if a in self.object_geom_ids else (b, a)
            side = self.hand_side[other]
            if side >= 0:
                hand_side, hand_region = int(side), int(self.hand_region[other])
                section = "palm" if other == self.palm_geom_ids[side] else "finger"
                category = f"{SIDES[side]}_{section}_{self._object_category}"
            else:
                category = f"{self._object_category}_ground" if self._geom_body[other] == 0 else "other"
        elif sa >= 0 and sb >= 0:
            category = f"{SIDES[sa]}_self" if sa == sb else "hand_hand"
        else:
            category = "other"
        frame = np.asarray(frame).reshape(3, 3)
        tangent = None if force is None else force[1] * frame[1] + force[2] * frame[2]
        return Contact(
            category, (self._geom_names[a], self._geom_names[b]), tuple(self._body_names[i] for i in bodies),
            tuple(map(float, position)), tuple(map(float, frame[0])), float(distance),
            tuple(map(float, friction)), None if force is None else float(force[0]),
            None if tangent is None else tuple(map(float, tangent)), hand_side, hand_region, object_geom,
        )


@dataclass(frozen=True)
class InitialState:
    finger_q: np.ndarray | None = None
    finger_qd: np.ndarray | None = None
    wrist_pose: np.ndarray | None = None
    wrist_twist: np.ndarray | None = None
    cube_pose: np.ndarray | None = None
    cube_twist: np.ndarray | None = None
    object_pose: np.ndarray | None = None
    object_twist: np.ndarray | None = None


@dataclass(frozen=True)
class PhysicsState:
    finger_q: np.ndarray
    finger_qd: np.ndarray
    wrist_pose: np.ndarray
    wrist_twist: np.ndarray
    cube_pose: np.ndarray
    cube_twist: np.ndarray
    fingertip_position: np.ndarray
    actuator_force: np.ndarray
    time: np.ndarray
    control_cycles: np.ndarray
    physics_substeps: np.ndarray
    requested_finger_command: np.ndarray
    applied_finger_command: np.ndarray
    requested_wrist_pose: np.ndarray
    prescribed_wrist_pose: np.ndarray
    prescribed_wrist_twist: np.ndarray

    @property
    def object_pose(self):
        return self.cube_pose

    @property
    def object_twist(self):
        return self.cube_twist


@dataclass(frozen=True)
class Contact:
    """Actual collider pair, world point, geom[0]→geom[1] normal, SI force on geom[1]."""

    category: str
    geom: tuple[str, str]
    body: tuple[str, str]
    position: tuple[float, float, float]
    normal: tuple[float, float, float]
    distance: float
    friction: tuple[float, ...]
    normal_force: float | None
    tangential_force: tuple[float, float, float] | None
    hand_side: int | None = None
    hand_region: int | None = None
    object_geom: int | None = None


@dataclass(frozen=True)
class ContactReport:
    """End-state constraints and the contacts used by each of the ten solves."""

    end: tuple[tuple[Contact, ...], ...]
    substeps: tuple[tuple[tuple[Contact, ...], ...], ...]
    peak_penetration: np.ndarray


def object_contact_regions(contacts, *, max_distance=0.0, min_normal_force=0.0):
    """Reduce force-bearing constraints to one Boolean per side and region."""
    active = np.zeros((len(SIDES), len(HAND_REGIONS)), dtype=bool)
    for contact in contacts:
        if (contact.object_geom is not None and contact.hand_side is not None and contact.hand_region is not None
                and contact.normal_force is not None and contact.normal_force > min_normal_force
                and contact.distance <= max_distance):
            active[contact.hand_side, contact.hand_region] = True
    return active


def _rows(value, nworld, shape, name):
    value = np.asarray(value, dtype=float)
    if value.shape not in (shape, (nworld, *shape)) or not np.isfinite(value).all():
        raise ValueError(f"{name}: expected finite values of shape {shape} or {(nworld, *shape)}")
    return np.broadcast_to(value, (nworld, *shape)).copy()


def _finite_state(*arrays):
    if not all(np.isfinite(value).all() for value in arrays):
        raise RuntimeError("Physics solver produced a nonfinite state")


class Physics:
    """Common command, reset, trajectory and contact semantics."""

    def __init__(self, model, num_envs, *, object_asset=None):
        if not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError("Expected at least one environment")
        if model is None:
            object_asset = load_object_asset("cube1") if object_asset is None else object_asset
            model = object_asset.load_model()
        self.model = model
        self.num_envs = num_envs
        self.layout = Layout(model, object_asset=object_asset)
        layout = self.layout
        shape = (num_envs, NUM_FINGER_COMMANDS)
        self._finger_command = np.zeros(shape)
        self._applied_finger_command = np.zeros(shape)
        self._requested_wrist_pose = np.broadcast_to(
            wxyz_to_xyzw(model.qpos0[layout.wrist_qpos]), (num_envs, 2, 7),
        ).copy()
        self._previous_wrist_target = self._requested_wrist_pose.copy()
        self._prescribed_wrist_pose = self._requested_wrist_pose.copy()
        self._prescribed_wrist_twist = np.zeros((num_envs, 2, 6))
        self._control_cycles = np.zeros(num_envs, dtype=np.int64)
        self._physics_substeps = np.zeros(num_envs, dtype=np.int64)
        self._contacts = ContactReport(tuple(() for _ in range(num_envs)), (), np.zeros(num_envs))
        self.last_substeps = ()

    def set_wrist_targets(self, poses):
        self._requested_wrist_pose = normalise_pose(_rows(poses, self.num_envs, (2, 7), "wrist poses"))

    def set_finger_targets(self, commands):
        self._finger_command = _rows(commands, self.num_envs, (NUM_FINGER_COMMANDS,), "finger targets")

    def reset(self, env_ids=None, initial_state=None):
        ids = np.arange(self.num_envs) if env_ids is None else np.asarray(env_ids)
        if ids.ndim != 1:
            raise ValueError("Expected unique, in-range integer environment IDs")
        if not len(ids):
            return
        if (ids.dtype.kind not in "iu" or np.any(ids < 0)
                or np.any(ids >= self.num_envs) or len(set(ids)) != len(ids)):
            raise ValueError("Expected unique, in-range integer environment IDs")
        state = InitialState() if initial_state is None else initial_state
        layout = self.layout
        count = len(ids)
        qpos = np.broadcast_to(self.model.qpos0, (count, self.model.nq)).copy()
        qvel = np.zeros((count, self.model.nv))
        if state.finger_q is not None:
            qpos[:, layout.finger_qpos] = _rows(state.finger_q, count, (NUM_FINGER_COMMANDS,), "initial finger q")
        finger_q = qpos[:, layout.finger_qpos]
        joint_limits = self.model.jnt_range[layout.joint_ids]
        if np.any(finger_q < joint_limits[:, 0]) or np.any(finger_q > joint_limits[:, 1]):
            raise ValueError("Initial finger position lies outside the physical joint range")
        if state.finger_qd is not None:
            qvel[:, layout.finger_qvel] = _rows(state.finger_qd, count, (NUM_FINGER_COMMANDS,), "initial finger qd")
        if state.object_pose is not None and state.cube_pose is not None:
            raise ValueError("Specify either object_pose or cube_pose")
        if state.object_twist is not None and state.cube_twist is not None:
            raise ValueError("Specify either object_twist or cube_twist")
        object_pose = state.cube_pose if state.object_pose is None else state.object_pose
        object_twist = state.cube_twist if state.object_twist is None else state.object_twist
        for name, pose, twist, pose_cols, twist_cols, shape in (
            ("wrist", state.wrist_pose, state.wrist_twist, layout.wrist_qpos, layout.wrist_qvel, (2,)),
            ("object", object_pose, object_twist, layout.object_qpos, layout.object_qvel, ()),
        ):
            if pose is not None:
                pose = normalise_pose(_rows(pose, count, (*shape, 7), f"initial {name} pose"))
                qpos[:, pose_cols] = xyzw_to_wxyz(pose)
            else:
                pose = wxyz_to_xyzw(qpos[:, pose_cols])
            if twist is not None:
                world_twist = _rows(twist, count, (*shape, 6), f"initial {name} twist")
                qvel[:, twist_cols] = twist_to_mujoco(pose, world_twist)
        ctrl = np.clip(finger_q, layout.lower, layout.upper)
        self._reset_backend(ids, qpos, qvel, ctrl)
        self._finger_command[ids] = finger_q
        self._applied_finger_command[ids] = ctrl
        self._requested_wrist_pose[ids] = wxyz_to_xyzw(qpos[:, layout.wrist_qpos])
        self._previous_wrist_target[ids] = self._requested_wrist_pose[ids]
        self._prescribed_wrist_pose[ids] = self._requested_wrist_pose[ids]
        self._prescribed_wrist_twist[ids] = 0
        self._control_cycles[ids] = 0
        self._physics_substeps[ids] = 0
        selected = set(ids)
        prior = self._contacts
        end = self._read_contacts_backend()
        self._contacts = ContactReport(
            tuple(end[env] if env in selected else prior.end[env] for env in range(self.num_envs)),
            tuple(tuple(() if env in selected else rows[env] for env in range(self.num_envs))
                  for rows in prior.substeps),
            np.where(np.isin(np.arange(self.num_envs), ids), 0.0, prior.peak_penetration),
        )
        self.last_substeps = ()

    def read_state(self):
        qpos, qvel, tips, force, time = self._state_backend()
        _finite_state(qpos, qvel, tips, force, time)
        layout = self.layout
        wrist_pose = wxyz_to_xyzw(qpos[:, layout.wrist_qpos])
        object_pose = wxyz_to_xyzw(qpos[:, layout.object_qpos])
        return PhysicsState(
            finger_q=qpos[:, layout.finger_qpos],
            finger_qd=qvel[:, layout.finger_qvel],
            wrist_pose=wrist_pose,
            wrist_twist=twist_from_mujoco(wrist_pose, qvel[:, layout.wrist_qvel]),
            cube_pose=object_pose,
            cube_twist=twist_from_mujoco(object_pose, qvel[:, layout.object_qvel]),
            fingertip_position=tips[:, layout.tip_ids],
            actuator_force=force[:, layout.finger_qvel],
            time=time.copy(),
            control_cycles=self._control_cycles.copy(),
            physics_substeps=self._physics_substeps.copy(),
            requested_finger_command=self._finger_command.copy(),
            applied_finger_command=self._applied_finger_command.copy(),
            requested_wrist_pose=self._requested_wrist_pose.copy(),
            prescribed_wrist_pose=self._prescribed_wrist_pose.copy(),
            prescribed_wrist_twist=self._prescribed_wrist_twist.copy(),
        )

    def step_control(self, capture_substeps=False, *, substep_observer=None):
        trajectory = WristTrajectory.between(self._previous_wrist_target, self._requested_wrist_pose)
        self._applied_finger_command = np.clip(self._finger_command, self.layout.lower, self.layout.upper)
        self._apply_finger_backend(self._applied_finger_command)
        self._physics_substeps.fill(0)
        states = []
        solved = []
        for step in range(SUBSTEPS):
            if substep_observer is not None:
                substep_observer.before_substep(step)
            self._step_backend(trajectory.qpos[step], trajectory.qvel)
            if substep_observer is not None:
                substep_observer.after_substep(step)
            self._physics_substeps += 1
            self._prescribed_wrist_pose = trajectory.pose[step + 1]
            self._prescribed_wrist_twist = trajectory.world_twist
            solved.append(self._read_contacts_backend())
            if capture_substeps:
                self._kinematics_backend()
                states.append(self.read_state())
        self._control_cycles += 1
        self._previous_wrist_target = trajectory.pose[-1].copy()
        # Recompute at the integrated endpoint without changing qpos, qvel or time.
        # Substep contact forces above belong to the solves that actually integrated.
        self._forward_backend()
        end = self._read_contacts_backend()
        peak = np.maximum(0.0, -np.asarray([
            min((contact.distance for rows in (*solved, end) for contact in rows[env]), default=0.0)
            for env in range(self.num_envs)
        ]))
        self._contacts = ContactReport(end, tuple(solved), peak)
        self.last_substeps = tuple(states)
        return self.read_state()

    def read_contacts(self):
        return self._contacts
