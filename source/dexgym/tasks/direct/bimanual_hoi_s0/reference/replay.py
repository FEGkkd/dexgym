"""Zero-residual physical replay with explicit object solver-boundary auditing."""

from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from ..physics.wrist_control import PHYSICS_DT, SUBSTEPS


def _numpy(value):
    return value.numpy() if hasattr(value, "numpy") else np.asarray(value)


class ObjectSolveAudit:
    """Record raw object writes and applied forces at both sides of the actual solver."""

    def __init__(self, physics, data):
        if physics.num_envs != 1:
            raise ValueError("Replay solver-boundary audit expects one world")
        self.physics = physics
        self.data = data
        self.expected = self.snapshot()
        self.steps = 0
        self.max_clock_step_error_s = 0.0
        self.failure = None

    def snapshot(self):
        data, physics = self.data, self.physics
        layout, model = physics.layout, physics.model
        qpos = _numpy(data.qpos).reshape(-1, model.nq)[0, layout.object_qpos].copy()
        qvel = _numpy(data.qvel).reshape(-1, model.nv)[0, layout.object_qvel].copy()
        applied = _numpy(data.xfrc_applied).reshape(-1, model.nbody, 6)[0, layout.object_body_id].copy()
        generalized = _numpy(data.qfrc_applied).reshape(-1, model.nv)[0, layout.object_qvel].copy()
        return dict(qpos=qpos, qvel=qvel, applied_wrench=applied, applied_generalized_force=generalized,
                    time=float(np.asarray(_numpy(data.time)).reshape(-1)[0]))

    def verify(self, snapshot, boundary):
        for field in ("qpos", "qvel", "time"):
            if not np.array_equal(snapshot[field], self.expected[field]):
                self.failure = dict(field=field, boundary=boundary, solver_step=self.steps)
                raise RuntimeError(f"Object solver state changed outside the solver: {field} at {boundary}")
        for field in ("applied_wrench", "applied_generalized_force"):
            if np.any(snapshot[field] != 0.0):
                self.failure = dict(field=field, boundary=boundary, solver_step=self.steps)
                raise RuntimeError(f"Unexpected external assistance on the object: {field} at {boundary}")

    def solve(self, step, model, data, *args, **kwargs):
        before = self.snapshot()
        self.verify(before, "solver_entry")
        outcome = step(model, data, *args, **kwargs)
        after = self.snapshot()
        if not all(np.isfinite(value).all() for value in after.values()):
            self.failure = dict(field="finite_state", boundary="solver_exit", solver_step=self.steps)
            raise RuntimeError("The object solver state is nonfinite")
        step_error = abs(after["time"] - before["time"] - PHYSICS_DT)
        self.max_clock_step_error_s = max(self.max_clock_step_error_s, step_error)
        if step_error > 3e-6:
            self.failure = dict(field="physics_clock", boundary="solver_exit", solver_step=self.steps)
            raise RuntimeError("Solver timestamp failed to advance by 2 ms")
        self.expected = after
        self.steps += 1
        self.verify(after, "solver_exit")
        return outcome

    def report(self):
        return dict(completed_audited_solves=self.steps, max_clock_step_error_s=self.max_clock_step_error_s,
                    failure=self.failure, checked_external_wrenches=True, checked_object_writes=True)


@contextmanager
def audit_object_solves(physics):
    """Temporarily wrap the installed synchronous solver binding in a one-world replay."""
    if isinstance(physics.data, tuple):
        import mujoco as module

        method, data = "mj_step", physics.data[0]
    else:
        import mujoco_warp as module

        method, data = "step", physics.data
    original = getattr(module, method)
    audit = ObjectSolveAudit(physics, data)

    def checked(model, current_data, *args, **kwargs):
        if current_data is data:
            return audit.solve(original, model, current_data, *args, **kwargs)
        return original(model, current_data, *args, **kwargs)

    with patch.object(module, method, checked):
        yield audit


@dataclass(frozen=True)
class ZeroReplay:
    report: dict
    trace: dict


def _orientation_error(actual, desired):
    # Use log-map magnitude in SO(3) instead of acos rounding near the identity.
    shape = np.shape(actual)[:-1]
    a = Rotation.from_quat(np.reshape(actual, (-1, 4)))
    b = Rotation.from_quat(np.reshape(desired, (-1, 4)))
    return np.rad2deg((a * b.inv()).magnitude()).reshape(shape)


def _contact_measurements(report):
    engagement = np.zeros((2, 6), dtype=bool)
    max_force = np.zeros((2, 6))
    forces_available = False
    for worlds in report.substeps or (report.end,):
        for hit in worlds[0]:
            side = getattr(hit, "hand_side", None)
            region = getattr(hit, "hand_region", None)
            if side is None or region is None or getattr(hit, "object_geom", None) is None:
                continue
            if hit.normal_force is not None:
                forces_available = True
                force = max(0., float(hit.normal_force))
                max_force[side, region] = max(max_force[side, region], force)
                engagement[side, region] |= force > 1e-6
            else:
                engagement[side, region] |= hit.distance <= 0
    return engagement, max_force, forces_available


def _record(state, contacts, reference, frame):
    wrist = state.wrist_pose[0]
    obj = state.object_pose[0]
    actual_twist = state.object_twist[0]
    expected_twist = reference.object_twist_ref[frame]
    hand_contact, max_force, valid_force = _contact_measurements(contacts)
    target = reference.object_pose_ref[frame]
    return dict(
        frame_id=reference.frame_ids[frame], frame_index=frame, time_s=state.time[0],
        control_cycles=state.control_cycles[0], physics_substeps=state.physics_substeps[0],
        finger_q=state.finger_q[0].copy(), finger_qd=state.finger_qd[0].copy(), wrist_pose=wrist.copy(),
        wrist_twist=state.wrist_twist[0].copy(), object_pose=obj.copy(), object_twist=actual_twist.copy(),
        target_object_pose=target.copy(), expected_finger_q=reference.q_ref[frame].copy(),
        expected_wrist_pose=reference.wrist_pose_ref[frame].copy(),
        requested_finger_command=state.requested_finger_command[0].copy(),
        applied_finger_command=state.applied_finger_command[0].copy(),
        requested_wrist_pose=state.requested_wrist_pose[0].copy(),
        actual_fingertips=state.fingertip_position[0].copy(),
        object_position_error_m=np.linalg.norm(obj[:3] - target[:3]),
        object_rotation_error_deg=_orientation_error(obj[3:], target[3:]),
        object_linear_velocity_error_mps=np.linalg.norm(actual_twist[:3] - expected_twist[:3]),
        object_angular_velocity_error_radps=np.linalg.norm(actual_twist[3:] - expected_twist[3:]),
        wrist_position_error_m=np.linalg.norm(wrist[:, :3] - reference.wrist_pose_ref[frame, :, :3], axis=-1),
        wrist_rotation_error_deg=_orientation_error(wrist[:, 3:], reference.wrist_pose_ref[frame, :, 3:]),
        finger_joint_error_rad=np.abs(state.finger_q[0] - reference.q_ref[frame]),
        expected_contact_intent=reference.contact_mask[frame].copy(),
        expected_contact_valid=reference.contact_valid[frame].copy(), hand_contact=hand_contact,
        normal_force_by_hand_region_n=max_force, measured_contact_forces_available=valid_force,
        max_penetration_m=contacts.peak_penetration[0],
    )


def _metrics(value):
    value = np.asarray(value)
    return dict(rmse=float(np.sqrt(np.mean(value**2))), p95=float(np.percentile(value, 95)), max=float(np.max(value)))


def _first_sustained(condition, steps=10):
    if len(condition) < steps:
        return None
    sequence = np.convolve(np.asarray(condition, dtype=np.int64), np.ones(steps, dtype=np.int64), mode="valid")
    indices = np.flatnonzero(sequence >= steps)
    return int(indices[0]) if len(indices) else None


def zero_residual_replay(physics, reference, *, start=0, horizon=None, on_frame=None, reward_terms=None):
    """Run k→k+1 goals with one explicit physical reset and a freely dynamic object."""
    if horizon is None:
        horizon = reference.control_intervals - start
    if (not isinstance(start, (int, np.integer)) or not isinstance(horizon, (int, np.integer))
            or start < 0 or horizon < 1 or start + horizon > reference.control_intervals):
        raise ValueError("Requested zero replay window lies outside the frozen reference")
    physics.reset(initial_state=reference.initial_state(start))
    boundary = physics.read_state()
    rows = [_record(boundary, physics.read_contacts(), reference, start)]
    if on_frame is not None:
        on_frame(physics, rows[-1])
    error = None
    reward_rows = []
    with audit_object_solves(physics) as audit:
        for frame in range(start + 1, start + horizon + 1):
            physics.set_finger_targets(reference.q_ref[frame])
            physics.set_wrist_targets(reference.wrist_pose_ref[frame])
            try:
                state = physics.step_control()
                audit.verify(audit.snapshot(), "after_control_tick")
            except (RuntimeError, ValueError, FloatingPointError) as failure:
                error = f"{type(failure).__name__}: {failure}"
                break
            contacts = physics.read_contacts()
            if reward_terms is not None:
                reward_rows.append(reward_terms(state, contacts, frame))
            rows.append(_record(state, contacts, reference, frame))
            if on_frame is not None:
                on_frame(physics, rows[-1])
        witness = audit.report()

    trace = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    trace["residual_actions"] = np.zeros((len(rows) - 1, 52), dtype=np.float32)
    trace["episode_physics_substeps"] = np.cumsum(trace["physics_substeps"], dtype=np.int64)
    if reward_rows:
        trace.update({f"reward_{name}": np.asarray([row[name] for row in reward_rows]) for name in reward_rows[0]})
    drop = _first_sustained(trace["target_object_pose"][:, 2] - trace["object_pose"][:, 2] > .1)
    position_failure = _first_sustained(trace["object_position_error_m"] > .1)
    rotation_failure = _first_sustained(trace["object_rotation_error_deg"] > 90.)
    last_frame = rows[-1]["frame_index"]
    completed = len(rows) - 1
    if error is None and (witness["completed_audited_solves"] != completed * SUBSTEPS
                          or not np.all(trace["physics_substeps"][1:] == SUBSTEPS)
                          or trace["physics_substeps"][0] != 0):
        error = "Expected ten actual audited physical solves per completed control interval"
    valid_contact = trace["expected_contact_valid"]
    tracked_contact = np.count_nonzero(valid_contact & trace["hand_contact"], axis=0)
    report = dict(
        status="EXECUTED" if error is None and completed == horizon else "ERROR", solver_error=error,
        reference_sha256=reference.sha256, backend=type(physics).__name__,
        start_index=int(start), last_executed_index=int(last_frame), requested_control_intervals=int(horizon),
        completed_control_intervals=completed, physics_substeps=int(trace["episode_physics_substeps"][-1]),
        planned_duration_s=float(reference.timestamps[start + horizon] - reference.timestamps[start]),
        actual_duration_s=float(trace["time_s"][-1]), gravity_mps2=np.asarray(physics.model.opt.gravity).tolist(),
        explicit_resets=1, mid_episode_resets=0, zero_residual_dimensions=52, solver_object_witness=witness,
        first_sustained_drop_index=None if drop is None else int(trace["frame_index"][drop]),
        first_sustained_drop_elapsed_s=None if drop is None else float(trace["time_s"][drop]),
        first_sustained_position_error_index=(
            None if position_failure is None else int(trace["frame_index"][position_failure])
        ),
        first_sustained_rotation_error_index=(
            None if rotation_failure is None else int(trace["frame_index"][rotation_failure])
        ),
        sustained_failure_diagnostics=dict(position_m=.1, downward_separation_m=.1, rotation_deg=90., steps=10),
        expected_contact_valid_by_hand_region=valid_contact.sum(axis=0).tolist(),
        observed_expected_contact_by_hand_region=tracked_contact.tolist(),
        actual_contact_count_by_hand_region=trace["hand_contact"].sum(axis=0).tolist(),
        reported_contact_forces_available=bool(trace["measured_contact_forces_available"].any()),
        max_penetration_m=float(trace["max_penetration_m"].max()),
    )
    for key in ("object_position_error_m", "object_rotation_error_deg", "object_linear_velocity_error_mps",
                "object_angular_velocity_error_radps", "wrist_position_error_m", "wrist_rotation_error_deg",
                "finger_joint_error_rad"):
        report[key] = _metrics(trace[key])
    return ZeroReplay(report, trace)
