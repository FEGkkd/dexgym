"""Geometry and real first-control-boundary qualification of reference start ticks."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .loader import CONTROL_DT, DEPTH_CHANNELS


HORIZONS = (50, 150, 400, 1232)


@dataclass(frozen=True)
class RSICriteria:
    """Pre-run criteria. 20 ms checks qualify initialization, not sustained tracking."""

    max_initial_penetration_m: float = 0.002
    max_first_cycle_penetration_m: float = 0.010
    max_first_contact_velocity_change_mps: float = 0.75
    max_first_angular_speed_radps: float = 40.0
    reset_tolerance: float = 2e-5


def layout_joint_names(layout):
    return tuple(layout.model.joint(int(index)).name for index in layout.joint_ids)


def horizon_mask(frame_mask, horizon):
    """Select starts that leave every requested k→k+1 interval available."""
    if (not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool)
            or not 1 <= horizon < len(frame_mask)):
        raise ValueError("Expected an integer horizon between 1 and the final source tick")
    mask = np.asarray(frame_mask, dtype=bool).copy()
    mask[-horizon:] = False
    return mask


@dataclass(frozen=True)
class RSIGeometry:
    mask: np.ndarray
    reasons: tuple[tuple[str, ...], ...]

    def eligible_starts(self, horizon):
        return np.flatnonzero(horizon_mask(self.mask, horizon))


def geometry_candidates(reference, layout, criteria=RSICriteria()):
    """Screen all named targets and archived pair penetrations without changing the source."""
    if reference.joint_names != layout_joint_names(layout):
        raise ValueError("Load the reference in the exact named Layout joint order")
    q = reference.q_ref
    out_of_bounds = ((q < layout.lower - 1e-9) | (q > layout.upper + 1e-9)).any(axis=1)
    depth_fails = reference.native_geometry_peak_depth_m > criteria.max_initial_penetration_m
    reasons = []
    for i in range(reference.num_states):
        names = [f"archived_{channel}_penetration" for channel, bad in
                 zip(DEPTH_CHANNELS, depth_fails[i], strict=True) if bad]
        if out_of_bounds[i]:
            names.append("joint_or_command_limit")
        if i + 1 < reference.num_states and out_of_bounds[i + 1]:
            names.append("first_command_limit")
        reasons.append(tuple(names))
    mask = np.asarray([not row for row in reasons])
    mask.setflags(write=False)
    return RSIGeometry(mask=mask, reasons=tuple(reasons))


def contact_depths(rows):
    """Return separate object, same-hand and two-hand collision depths in metres."""
    depths = np.zeros(3)
    for contact in rows:
        if contact.distance >= 0:
            continue
        kind = contact.category
        if (getattr(contact, "object_geom", None) is not None
                or kind.endswith(("_object", "_cube")) or kind in ("cube_ground", "object_ground")):
            channel = 0
        elif kind.endswith("_self"):
            channel = 1
        elif kind == "hand_hand":
            channel = 2
        else:
            continue
        depths[channel] = max(depths[channel], -float(contact.distance))
    return depths


def _pose_error(actual, expected):
    delta = actual[..., :3] - expected[..., :3]
    measured = Rotation.from_quat(actual[..., 3:].reshape(-1, 4))
    wanted = Rotation.from_quat(expected[..., 3:].reshape(-1, 4))
    return max(float(np.abs(delta).max()), float((measured * wanted.inv()).magnitude().max()))


def _reset_error(state, initial):
    errors = [
        _pose_error(state.wrist_pose[0], initial.wrist_pose),
        _pose_error(state.object_pose[0], initial.object_pose),
        _pose_error(state.requested_wrist_pose[0], initial.wrist_pose),
    ]
    arrays = (
        (state.finger_q[0], initial.finger_q),
        (state.finger_qd[0], initial.finger_qd),
        (state.wrist_twist[0], initial.wrist_twist),
        (state.object_twist[0], initial.object_twist),
        (state.requested_finger_command[0], initial.finger_q),
        (state.applied_finger_command[0], initial.finger_q),
    )
    return max(*errors, *(float(np.abs(a - b).max()) for a, b in arrays), abs(float(state.time[0])))


def _first_cycle(physics, reference, frame, criteria):
    initial = reference.initial_state(frame)
    physics.reset(initial_state=initial)
    boundary = physics.read_state()
    reset_error = _reset_error(boundary, initial)
    depths = contact_depths(physics.read_contacts().end[0])
    reasons = []
    if (not np.isfinite(reset_error) or reset_error > criteria.reset_tolerance
            or boundary.control_cycles[0] != 0 or boundary.physics_substeps[0] != 0):
        reasons.append("reset_boundary_or_command_history")
    if np.any(depths > criteria.max_initial_penetration_m):
        reasons.append("physical_reset_penetration")
    row = dict(reset_error=reset_error, reset_depth_m=depths.tolist())
    if reasons:
        return row, reasons

    # k is both the real initialized state and the prior command. Goal k+1 advances one physical tick.
    target_q = reference.q_ref[frame + 1]
    target_wrist = reference.wrist_pose_ref[frame + 1]
    physics.set_finger_targets(target_q)
    physics.set_wrist_targets(target_wrist)
    after = physics.step_control()
    contacts = physics.read_contacts()
    delta_velocity = after.object_twist[0, :3] - boundary.object_twist[0, :3]
    elapsed = float(after.time[0] - boundary.time[0])
    net_contact_dv = float(np.linalg.norm(delta_velocity - np.asarray(physics.model.opt.gravity) * elapsed))
    mass = float(physics.model.body_mass[physics.layout.object_body_id])
    peak = float(contacts.peak_penetration[0])
    angular_speed = float(np.linalg.norm(after.object_twist[0, 3:]))
    first_contact_force = max(
        (float(hit.normal_force) for worlds in contacts.substeps for hit in worlds[0]
         if hit.normal_force is not None and getattr(hit, "object_geom", None) is not None),
        default=0.0,
    )
    row.update(first_cycle_s=elapsed, first_cycle_depth_m=peak, first_non_gravity_dv_mps=net_contact_dv,
               first_net_contact_impulse_estimate_ns=mass * net_contact_dv,
               first_angular_speed_radps=angular_speed, first_object_hand_normal_force_n=first_contact_force,
               first_finger_step_max_rad=float(np.abs(target_q - initial.finger_q).max()),
               first_wrist_translation_step_max_m=float(np.linalg.norm(
                   target_wrist[..., :3] - initial.wrist_pose[..., :3], axis=-1).max()))
    if (not np.isfinite((elapsed, net_contact_dv, peak, angular_speed)).all()
            or abs(elapsed - CONTROL_DT) > criteria.reset_tolerance or after.control_cycles[0] != 1
            or after.physics_substeps[0] != 10 or
            not np.allclose(after.applied_finger_command[0], target_q, rtol=0., atol=criteria.reset_tolerance)
            or _pose_error(after.requested_wrist_pose[0], target_wrist) > criteria.reset_tolerance):
        reasons.append("first_command_or_clock")
    if peak > criteria.max_first_cycle_penetration_m:
        reasons.append("first_cycle_penetration")
    if net_contact_dv > criteria.max_first_contact_velocity_change_mps:
        reasons.append("first_cycle_excess_contact_impulse")
    if angular_speed > criteria.max_first_angular_speed_radps:
        reasons.append("first_cycle_excess_angular_speed")
    return row, reasons


@dataclass(frozen=True)
class RSIQualification:
    geometry: RSIGeometry
    mask: np.ndarray
    rows: tuple[dict, ...]
    criteria: RSICriteria
    backend: str

    def eligible_starts(self, horizon):
        return np.flatnonzero(horizon_mask(self.mask, horizon))

    def report(self, reference, horizons=HORIZONS):
        def counts(h):
            return {"geometry": int(len(self.geometry.eligible_starts(h))),
                    "physical": int(len(self.eligible_starts(h)))}

        return dict(
            status="PASS" if self.mask[0] and self.mask.any() else "FAIL",
            backend=self.backend, reference_sha256=reference.sha256,
            criteria=asdict(self.criteria), total_frames=reference.num_states,
            geometry_valid_frames=int(self.geometry.mask.sum()), physically_qualified_starts=int(self.mask.sum()),
            start_frame_zero_qualified=bool(self.mask[0]),
            counts_by_control_horizon={str(h): counts(h) for h in horizons},
            eligible_start_ids_by_control_horizon={str(h): self.eligible_starts(h).tolist() for h in horizons},
            rows=list(self.rows),
        )


def qualify_rsi(reference, physics, criteria=RSICriteria(), *, frames=None):
    """Use single-world real reset and solve calls and record every frame's eligibility."""
    if physics.num_envs != 1:
        raise ValueError("Physical RSI qualification uses one explicit simulator world")
    geometry = geometry_candidates(reference, physics.layout, criteria)
    eligible = np.zeros(reference.num_states, dtype=bool)
    selected = set(range(reference.control_intervals) if frames is None else frames)
    if any(not isinstance(frame, (int, np.integer)) or not 0 <= frame < reference.control_intervals
           for frame in selected):
        raise ValueError("Physical qualification frames must leave one full control interval")
    rows = []
    for frame in range(reference.num_states):
        reasons = list(geometry.reasons[frame])
        row = dict(index=frame, source_frame_id=int(reference.frame_ids[frame]),
                   archived_depth_m=reference.native_geometry_peak_depth_m[frame].tolist(),
                   physical_probe_attempted=False)
        if frame == reference.control_intervals:
            reasons.append("no_remaining_control_interval")
        elif not reasons and frame not in selected:
            reasons.append("physical_probe_not_requested")
        elif not reasons:
            row["physical_probe_attempted"] = True
            try:
                measurements, rejects = _first_cycle(physics, reference, frame, criteria)
                row.update(measurements)
                reasons.extend(rejects)
            except (RuntimeError, ValueError, FloatingPointError) as error:
                row["error"] = f"{type(error).__name__}: {error}"
                reasons.append("physics_reset_or_step_exception")
        eligible[frame] = not reasons
        row.update(eligible=bool(eligible[frame]), reasons=reasons)
        rows.append(row)
    eligible.setflags(write=False)
    return RSIQualification(geometry=geometry, mask=eligible, rows=tuple(rows), criteria=criteria,
                            backend=type(physics).__name__)
