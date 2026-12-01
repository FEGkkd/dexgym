"""Shared backend contract for the floating-hand physics scene."""

from dataclasses import dataclass

import mujoco
import numpy as np

from ..assets.build_assets import ACTUATOR_BINDINGS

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
NUM_FINGER_COMMANDS = 40


def _joint_columns(joints, address, size):
    return np.asarray([np.arange(int(getattr(joint, address).item()), int(getattr(joint, address).item()) + size)
                       for joint in joints])


class Layout:
    """Validate and freeze the canonical SDK-name-to-model mapping."""

    def __init__(self, model):
        self.model = model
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
        self.cube_body_id = model.body("cube1").id
        self.cube_geom_id = model.geom("cube1_collision").id
        self.palm_geom_ids = np.asarray([model.geom(f"{side[0]}_palm_collision").id for side in SIDES])
        self.tip_ids = np.asarray([[model.site(f"{side[0]}_{finger}_tip").id for finger in FINGERS] for side in SIDES])
        roots = [model.joint(f"{side}_wrist_free") for side in SIDES] + [model.joint("cube1_free")]
        if any(joint.type.item() != mujoco.mjtJoint.mjJNT_FREE for joint in roots):
            raise ValueError("Wrists and Cube1 must be free bodies")
        if [model.jnt_bodyid[joint.id] for joint in roots] != [*self.wrist_ids, self.cube_body_id]:
            raise ValueError("A free joint is attached to the wrong scene body")
        self.wrist_qpos = _joint_columns(roots[:2], "qposadr", 7)
        self.wrist_qvel = _joint_columns(roots[:2], "dofadr", 6)
        self.cube_qpos = _joint_columns(roots[2:], "qposadr", 7)[0]
        self.cube_qvel = _joint_columns(roots[2:], "dofadr", 6)[0]
        if np.any(model.dof_armature[self.cube_qvel] != 0):
            raise ValueError("Cube1 must not have a virtual drive inertia")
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
        for body in range(1, model.nbody):
            if self._body_side[body] < 0:
                self._body_side[body] = self._body_side[model.body_parentid[body]]
        if not np.array_equal(self._body_side[model.jnt_bodyid[self.joint_ids]], np.repeat([0, 1], 20)):
            raise ValueError("A canonical actuator drives the wrong hand")
        if not np.array_equal(self._body_side[model.site_bodyid[self.tip_ids]], np.repeat([[0], [1]], 5, axis=1)):
            raise ValueError("Fingertip sites must belong to the named side")
        self._geom_body = model.geom_bodyid.copy()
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
                      visual_geom_id=model.geom("cube1_visual").id),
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
        if self.cube_geom_id in (a, b):
            other = b if a == self.cube_geom_id else a
            side = self._body_side[self._geom_body[other]]
            if side >= 0:
                section = "palm" if other == self.palm_geom_ids[side] else "finger"
                category = f"{SIDES[side]}_{section}_cube"
            else:
                category = "cube_ground" if self._geom_body[other] == 0 else "other"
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
            None if tangent is None else tuple(map(float, tangent)),
        )


@dataclass(frozen=True)
class InitialState:
    finger_q: np.ndarray | None = None
    finger_qd: np.ndarray | None = None
    wrist_pose: np.ndarray | None = None
    wrist_twist: np.ndarray | None = None
    cube_pose: np.ndarray | None = None
    cube_twist: np.ndarray | None = None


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


@dataclass(frozen=True)
class ContactReport:
    """End-state constraints and the contacts used by each of the ten solves."""

    end: tuple[tuple[Contact, ...], ...]
    substeps: tuple[tuple[tuple[Contact, ...], ...], ...]
    peak_penetration: np.ndarray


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

    def __init__(self, model, num_envs):
        if not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError("Expected at least one environment")
        self.model = model
        self.num_envs = num_envs
        self.layout = Layout(model)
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
        for name, pose_cols, twist_cols, shape in (
            ("wrist", layout.wrist_qpos, layout.wrist_qvel, (2,)),
            ("cube", layout.cube_qpos, layout.cube_qvel, ()),
        ):
            pose = getattr(state, f"{name}_pose")
            twist = getattr(state, f"{name}_twist")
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
        cube_pose = wxyz_to_xyzw(qpos[:, layout.cube_qpos])
        return PhysicsState(
            finger_q=qpos[:, layout.finger_qpos],
            finger_qd=qvel[:, layout.finger_qvel],
            wrist_pose=wrist_pose,
            wrist_twist=twist_from_mujoco(wrist_pose, qvel[:, layout.wrist_qvel]),
            cube_pose=cube_pose,
            cube_twist=twist_from_mujoco(cube_pose, qvel[:, layout.cube_qvel]),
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

    def step_control(self, capture_substeps=False):
        trajectory = WristTrajectory.between(self._previous_wrist_target, self._requested_wrist_pose)
        self._applied_finger_command = np.clip(self._finger_command, self.layout.lower, self.layout.upper)
        self._apply_finger_backend(self._applied_finger_command)
        self._physics_substeps.fill(0)
        states = []
        solved = []
        for step in range(SUBSTEPS):
            self._step_backend(trajectory.qpos[step], trajectory.qvel)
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
