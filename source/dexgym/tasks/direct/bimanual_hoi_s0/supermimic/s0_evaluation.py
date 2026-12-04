"""Compute S0 physical-trace metrics without running any physical steps."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


CONTROL_DT = .02
PHYSICS_DT = .002
SUBSTEPS = 10
SIDES = ("left", "right")
PENETRATION_CHANNELS = ("hand_object", "self", "cross_hand")
PENETRATION_THRESHOLDS_MM = (2., 5., 10., 15., 25.)
CONTACT_MIN_REGION_LOAD_N = .05
CONTACT_MAX_DISTANCE_M = .0005
ACTION_SATURATION = .999
MIN_SPIN_SPEED_RAD_S = .05
WINDOW_LIMITS = (15., 30., 15., 30.)
TERMINAL_FLAGS = ("dropped", "failure", "numerical_failure", "overflow", "reference_end", "truncated")


def _norm(values):
    return np.linalg.norm(values, axis=-1)


def distribution(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite metric sample")
    if not values.size:
        return dict(n=0, rms=None, p50=None, p95=None, max=None)
    p50, p95 = np.percentile(values, (50, 95))
    return dict(n=int(values.size), rms=float(np.sqrt(np.mean(values**2))),
                p50=float(p50), p95=float(p95), max=float(values.max()))


def _angle_deg(first, second):
    shape = np.shape(first)[:-1]
    delta = Rotation.from_quat(first.reshape(-1, 4)) * Rotation.from_quat(second.reshape(-1, 4)).inv()
    return np.rad2deg(delta.magnitude()).reshape(shape)


def _rotate_inverse(pose, points):
    shape = points.shape
    rotation = Rotation.from_quat(np.broadcast_to(pose[..., 3:], (*shape[:-1], 4)).reshape(-1, 4))
    return rotation.inv().apply((points - pose[..., :3]).reshape(-1, 3)).reshape(shape)


def _relative(child, parent):
    shape = child.shape
    parent = np.broadcast_to(parent, shape)
    pr = Rotation.from_quat(parent[..., 3:].reshape(-1, 4))
    cr = Rotation.from_quat(child[..., 3:].reshape(-1, 4))
    return np.concatenate((_rotate_inverse(parent, child[..., :3]),
                           (pr.inv() * cr).as_quat().reshape(*shape[:-1], 4)), axis=-1)


def _pose_error(actual, target):
    return dict(position_mm=distribution(_norm(actual[..., :3] - target[..., :3]) * 1000),
                rotation_deg=distribution(_angle_deg(actual[..., 3:], target[..., 3:])))


def _twist_error(actual, target):
    error = actual - target
    return dict(linear_m_s=distribution(_norm(error[..., :3])),
                angular_rad_s=distribution(_norm(error[..., 3:])))


def _relative_twist(child, child_twist, parent, parent_twist):
    shape = child_twist.shape
    parent = np.broadcast_to(parent, child.shape)
    parent_twist = np.broadcast_to(parent_twist, shape)
    rotation = Rotation.from_quat(parent[..., 3:].reshape(-1, 4))
    delta = child_twist - parent_twist
    linear = delta[..., :3] - np.cross(parent_twist[..., 3:], child[..., :3] - parent[..., :3])
    return np.concatenate((rotation.inv().apply(linear.reshape(-1, 3)).reshape(*shape[:-1], 3),
                           rotation.inv().apply(delta[..., 3:].reshape(-1, 3)).reshape(*shape[:-1], 3)),
                          axis=-1)


def _array(data, name, shape, kind="f"):
    values = np.asarray(data[name])
    if values.shape != shape or values.dtype.kind not in kind or not np.isfinite(values).all():
        raise ValueError(f"{name} requires {shape} finite values of type {kind}, got {values.shape} {values.dtype}")
    return values.astype(np.float64) if values.dtype.kind == "f" else values


def _clock(trace, planned):
    n = len(trace["frame_index"])
    if n < 1 or planned <= 0 or n > planned + 1:
        raise ValueError("Invalid observed state or planned control count")
    ids = _array(trace, "frame_index", (n,), "iu")
    time = _array(trace, "physical_time_s", (n,))
    if ids[0] < 0 or np.any(np.diff(ids) != 1) or not np.allclose(np.diff(time), CONTROL_DT, rtol=0, atol=2e-5):
        raise ValueError("Expected consecutive reference frames and a continuous 50 Hz solver clock")
    gravity = _array(trace, "gravity_vector_m_s2", (3,))
    if not np.allclose(gravity, (0, 0, -9.81), rtol=0, atol=1e-6):
        raise ValueError("S0 physical metrics require the nominal 1g solver gravity")
    flags = {name: _array(trace, name, (n - 1,), "b") for name in TERMINAL_FLAGS}
    if any(flag[:-1].any() for flag in flags.values()):
        raise ValueError("An episode event precedes the last recorded action")
    if n == planned + 1 and not any(flag.any() for flag in flags.values()):
        raise ValueError("A full-length trace must record its terminal event")
    counts = {name: int(flag.sum()) for name, flag in flags.items()}
    clean = not any(counts[name] for name in ("dropped", "failure", "numerical_failure", "overflow"))
    info = dict(start_frame=int(ids[0]), end_frame=int(ids[-1]), observed_control_intervals=n - 1,
                planned_control_intervals=planned, completed=bool(n == planned + 1 and clean),
                elapsed_solver_s=float(time[-1] - time[0]), gravity_vector_m_s2=gravity.tolist(),
                expected_observed_physics_substeps=(n - 1) * SUBSTEPS, terminal_counts=counts)
    return ids, info


def _jitter(values, cutoff_hz=8.):
    """Return the mean-square 8–25 Hz velocity energy with a Hann power correction."""
    count = len(values)
    if count < 8:
        return None
    x = values - values.mean(axis=0)
    window = np.hanning(count)
    freq = np.fft.rfftfreq(count, CONTROL_DT)
    weights = np.full(len(freq), 2.)
    weights[0] = 1.
    if count % 2 == 0:
        weights[-1] = 1.
    power = np.square(np.abs(np.fft.rfft(x * window[:, None], axis=0))).sum(axis=-1)
    energy = power * weights / (count * np.square(window).sum())
    return dict(n_control_samples=count, frequency_low_hz=cutoff_hz, nyquist_hz=.5 / CONTROL_DT,
                band_mean_square=float(energy[freq >= cutoff_hz].sum()),
                band_fraction=float(energy[freq >= cutoff_hz].sum() / energy.sum()) if energy.sum() else None)


def _motion(obj, target, actual_twist, target_twist, bounded):
    actual_path = float(_angle_deg(obj[1:, 3:], obj[:-1, 3:]).sum())
    target_path = float(_angle_deg(target[1:, 3:], target[:-1, 3:]).sum())
    info = dict(actual_cumulative_rotation_deg=actual_path, reference_cumulative_rotation_deg=target_path,
                excess_rotation_deg=actual_path - target_path,
                excess_rotation_fraction=actual_path / target_path - 1. if target_path > 1e-9 else None,
                bounded_action_rate_per_s=distribution(_norm(np.diff(bounded, axis=0) / CONTROL_DT)),
                bounded_action_acceleration_per_s2=distribution(
                    _norm(np.diff(bounded, n=2, axis=0) / CONTROL_DT**2)))
    for tag, span in (("linear", slice(0, 3)), ("angular", slice(3, 6))):
        real, goal = actual_twist[:, span], target_twist[:, span]
        actual_accel, ref_accel = np.diff(real, axis=0) / CONTROL_DT, np.diff(goal, axis=0) / CONTROL_DT
        info[f"{tag}_acceleration"] = dict(actual=distribution(_norm(actual_accel)),
                                           reference=distribution(_norm(ref_accel)),
                                           error=distribution(_norm(actual_accel - ref_accel)))
        info[f"{tag}_velocity_jitter"] = dict(actual=_jitter(real[1:]), reference=_jitter(goal[1:]),
                                              error=_jitter((real - goal)[1:]))
    return info


def _penetration(depth, substep_depth=None):
    n = len(depth)
    sections = {}
    if substep_depth is not None and ((substep_depth < 0).any()
                                      or not np.allclose(substep_depth.max(axis=1), depth, rtol=0, atol=1e-7)):
        raise ValueError("500 Hz depths do not match the control cycle peaks")
    for i, (name, column) in enumerate(zip(PENETRATION_CHANNELS, depth.T * 1000, strict=True)):
        solved_mm = substep_depth[:, :, i].reshape(-1) * 1000 if substep_depth is not None else None
        thresholds = {}
        for threshold in PENETRATION_THRESHOLDS_MM:
            affected = int((column > threshold).sum())
            row = dict(
                affected_control_intervals=affected, control_interval_denominator=n,
                affected_interval_time_s=affected * CONTROL_DT,
                physics_substep_duration_bounds_s=[affected * PHYSICS_DT, affected * CONTROL_DT])
            if solved_mm is not None:
                row["affected_physics_substeps"] = int((solved_mm > threshold).sum())
                row["physics_substep_denominator"] = solved_mm.size
                row["measured_physics_substep_duration_s"] = row["affected_physics_substeps"] * PHYSICS_DT
            thresholds[f"{threshold:g}"] = row
        sections[name] = dict(cycle_peak_mm=distribution(column), thresholds_mm=thresholds,
                              physics_substep_mm=distribution(solved_mm) if solved_mm is not None else None)
    return sections


def _run_count_and_max_s(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    start, end = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return dict(runs=int(start.size), longest_run_s=float((end - start).max(initial=0) * PHYSICS_DT))


def _contacts(trace, evidence, ids, target_twist):
    if evidence is None and "contact_region_load_n" not in trace:
        return None, None
    n = len(ids) - 1
    shape = (n, SUBSTEPS, 2, 6)
    if evidence is not None:
        if not np.array_equal(_array(evidence, "frame_index", (n,), "iu"), ids[1:]):
            raise ValueError("Contact evidence is not aligned to solved endpoint frames")
        load = _array(evidence, "regional_normal_load_n", shape)
        projected = _array(evidence, "torque_projection_nm", shape[:-1])
    else:
        load = _array(trace, "contact_region_load_n", shape)
        moment = _array(trace, "contact_hand_moment_nm", (n, SUBSTEPS, 2, 3))
        omega = target_twist[1:, 3:]
        unit_axis = omega / np.maximum(_norm(omega)[:, None], 1e-9)
        projected = np.einsum("tshi,ti->tsh", moment, unit_axis)
    loaded_regions = load > CONTACT_MIN_REGION_LOAD_N
    fractions = _array(trace, "contact_fraction", (n, 2, 6))
    if (load < 0).any() or not np.allclose(loaded_regions.mean(1), fractions, rtol=0, atol=3e-8):
        raise ValueError("500 Hz contact loads disagree with the archived 50 Hz contact fractions")
    if evidence is not None and "regional_loaded_contact" in evidence:
        if not np.array_equal(loaded_regions, _array(evidence, "regional_loaded_contact", shape, "b")):
            raise ValueError("Contact load threshold does not match the archive")
    hand_load = load.sum(-1).reshape(-1, 2)
    active = loaded_regions.any(-1).reshape(-1, 2)
    torque = projected.reshape(-1, 2)
    left, right = active.T
    both = left & right
    roles = (("neither", ~left & ~right), ("left_only", left & ~right),
             ("right_only", right & ~left), ("both", both))
    impulses = hand_load.sum(axis=0) * PHYSICS_DT
    spin_moving = np.repeat(_norm(target_twist[1:, 3:]) >= MIN_SPIN_SPEED_RAD_S, SUBSTEPS)
    provider = np.where(spin_moving & (np.maximum(torque[:, 0], torque[:, 1]) > 0.),
                        np.where(torque[:, 0] >= torque[:, 1], 1, 2), 0)
    comparable = (provider[1:] != 0) & (provider[:-1] != 0)
    right_force_share = hand_load[both, 1] / hand_load[both].sum(axis=1)
    contacts = dict(physics_substep_denominator=len(active),
                    solver_contact_criteria=dict(max_distance_m=CONTACT_MAX_DISTANCE_M,
                                                 min_region_load_n_strict=CONTACT_MIN_REGION_LOAD_N),
                    object_region_normal_load_sum_n={side: distribution(hand_load[:, i])
                                                    for i, side in enumerate(SIDES)},
                    scalar_normal_impulse_ns={side: float(impulses[i]) for i, side in enumerate(SIDES)},
                    normal_impulse_right_share=float(impulses[1] / impulses.sum()) if impulses.sum() else None,
                    both_loaded_min_hand_normal_load_n=distribution(hand_load[both].min(axis=1)),
                    both_loaded_right_normal_load_share=distribution(right_force_share))
    coordination = dict(
        physics_substep_denominator=len(active),
        loaded_contact_counts=dict(left=int(left.sum()), right=int(right.sum()), both=int(both.sum())),
        loaded_contact_percent={side: float(mask.mean() * 100) if len(mask) else None
                                for side, mask in (("left", left), ("right", right), ("both", both))},
        load_contact_role_substeps={name: int(mask.sum()) for name, mask in roles},
        load_contact_role_runs={name: _run_count_and_max_s(mask) for name, mask in roles},
        projected_torque=dict(
            all_substep_denominator=len(torque),
            signed_impulse_nms=(torque.sum(axis=0) * PHYSICS_DT).tolist(),
            absolute_impulse_nms=(np.abs(torque).sum(axis=0) * PHYSICS_DT).tolist(),
            forward_impulse_nms=(np.maximum(torque, 0.).sum(axis=0) * PHYSICS_DT).tolist(),
            moving_min_reference_spin_rad_s=MIN_SPIN_SPEED_RAD_S,
            moving_substeps=int(spin_moving.sum()), forward_proxy_left_substeps=int((provider == 1).sum()),
            forward_proxy_right_substeps=int((provider == 2).sum()),
            adjacent_active_forward_proxy_pairs=int(comparable.sum()),
            adjacent_forward_proxy_switches=int((comparable & (provider[:-1] != provider[1:])).sum()),
        ),
    )
    if evidence is not None:
        gap_names = ("reference", "physical", "reference_hand_physical_cube", "physical_hand_reference_cube")
        gaps = {name: _array(evidence, f"{name}_regional_gap_mm", (n, 2, 6)) for name in gap_names}
        active_control = active.reshape(n, SUBSTEPS, 2).any(axis=1)
        reference_near = gaps["reference"].min(axis=-1) <= 2.
        coordination["geometry_and_solved_contact"] = {
            side: dict(minimum_regional_clearance_mm={name: distribution(v[:, i].min(axis=-1))
                                                     for name, v in gaps.items()},
                       physical_minus_ref_region_gap_mm=distribution(np.abs(
                           gaps["physical"][:, i] - gaps["reference"][:, i])),
                       reference_within_2_mm_control_intervals=int(reference_near[:, i].sum()),
                       reference_within_2_mm_with_no_solved_load=int((reference_near[:, i] & ~active_control[:, i]).sum()),
                       solved_load_control_intervals=int(active_control[:, i].sum()),
                       control_interval_denominator=n)
            for i, side in enumerate(SIDES)}
    return contacts, coordination


def evaluate_trace(trace, reference, *, planned, contact_evidence=None, actual_hand_points=None):
    """Use endpoint alignment for tracking, ten measured substeps per action for contact."""
    ids, coverage = _clock(trace, planned)
    n = len(ids)
    if ids[-1] >= len(reference.object_pose_ref):
        raise ValueError("Trace extends beyond the supplied reference")
    if n < 2:
        raise ValueError("Kinematic metrics require at least one observed interval")
    obj, wrist = _array(trace, "actual_object_pose", (n, 7)), _array(trace, "actual_wrist_pose", (n, 2, 7))
    for pose in (obj, wrist):
        if not np.allclose(_norm(pose[..., 3:]), 1., rtol=0, atol=1e-5):
            raise ValueError("Trace pose must contain unit XYZW quaternions")
    twist = _array(trace, "actual_object_twist", (n, 6))
    wrist_twist = _array(trace, "actual_wrist_twist", (n, 2, 6))
    raw, bounded = _array(trace, "sampled_action", (n - 1, 52)), _array(trace, "bounded_action", (n - 1, 52))
    if np.any(np.abs(bounded) > 1 + 1e-6):
        raise ValueError("A bounded action exceeds the normalized envelope")
    depth = _array(trace, "penetration_m", (n - 1, 3))
    if (depth < 0).any():
        raise ValueError("Penetration peaks must be nonnegative")
    target_obj, target_wrist = reference.object_pose_ref[ids], reference.wrist_pose_ref[ids]
    target_twist, target_wrist_twist = reference.object_twist_ref[ids], reference.wrist_twist_ref[ids]
    finger = _array(trace, "actual_finger_q", (n, 40))[1:].reshape(n - 1, 2, 20)
    ref_finger = reference.q_ref[ids[1:]].reshape(n - 1, 2, 20)
    object_relative = _relative(wrist[1:], obj[1:, None, :])
    reference_relative = _relative(target_wrist[1:], target_obj[1:, None, :])
    object_relative_twist = _relative_twist(wrist[1:], wrist_twist[1:], obj[1:, None, :], twist[1:, None, :])
    reference_relative_twist = _relative_twist(target_wrist[1:], target_wrist_twist[1:],
                                               target_obj[1:, None, :], target_twist[1:, None, :])
    tracking = dict(post_reset_state_denominator=n - 1,
                    object_pose=_pose_error(obj[1:], target_obj[1:]),
                    object_twist=_twist_error(twist[1:], target_twist[1:]), hands={})
    for i, side in enumerate(SIDES):
        hand = dict(finger_joint_error_deg=distribution(np.rad2deg(np.abs(finger[:, i] - ref_finger[:, i]))),
                    wrist_pose=_pose_error(wrist[1:, i], target_wrist[1:, i]),
                    wrist_twist=_twist_error(wrist_twist[1:, i], target_wrist_twist[1:, i]),
                    wrist_in_object=_pose_error(object_relative[:, i], reference_relative[:, i]),
                    wrist_twist_in_object=_twist_error(object_relative_twist[:, i], reference_relative_twist[:, i]))
        if actual_hand_points is not None:
            actual = np.asarray(actual_hand_points)[1:, i]
            target = reference.hand_points_ref[ids[1:], i]
            if actual.shape != target.shape or not np.isfinite(actual).all():
                raise ValueError("Actual hand-point shape or values differ from the modeled reference")
            hand.update(keypoints_world_mm=distribution(_norm(actual - target) * 1000),
                        keypoints_wrist_local_mm=distribution(1000 * _norm(
                            _rotate_inverse(wrist[1:, i, None, :], actual)
                            - _rotate_inverse(target_wrist[1:, i, None, :], target))),
                        keypoints_object_local_mm=distribution(1000 * _norm(
                            _rotate_inverse(obj[1:, None, :], actual)
                            - _rotate_inverse(target_obj[1:, None, :], target))))
        tracking["hands"][side] = hand
    tracking["right_wrist_in_left_wrist"] = _pose_error(
        _relative(wrist[1:, 1], wrist[1:, 0]), _relative(target_wrist[1:, 1], target_wrist[1:, 0]))
    force, coordination = _contacts(trace, contact_evidence, ids, target_twist)
    motion = _motion(obj, target_obj, twist, target_twist, bounded)
    motion["saturation"] = {
        name: dict(count=int(condition.sum()), denominator=condition.size, fraction=float(condition.mean()))
        for name, condition in (("bounded_abs_ge_0_999", np.abs(bounded) >= ACTION_SATURATION),
                                ("raw_abs_gt_1", np.abs(raw) > 1.),
                                ("raw_abs_ge_0_999_historical", np.abs(raw) >= ACTION_SATURATION))
    }
    bounded_by_group = (("finger_component", bounded[:, :40]),
                        ("wrist_translation_vector", _norm(bounded[:, 40:46].reshape(-1, 2, 3))),
                        ("wrist_rotation_vector", _norm(bounded[:, 46:52].reshape(-1, 2, 3))))
    motion["bounded_saturation_by_group"] = {
        name: dict(count=int((np.abs(value) >= ACTION_SATURATION).sum()), denominator=value.size)
        for name, value in bounded_by_group
    }
    if force is not None and "contact_peak_normal_n" in trace:
        point_peak = _array(trace, "contact_peak_normal_n", (n - 1, 2, 6))
        force["per_cycle_peak_point_normal_load_n"] = {
            side: distribution(point_peak[:, i].max(axis=-1)) for i, side in enumerate(SIDES)
        }
    substep_depth = (_array(trace, "penetration_substep_m", (n - 1, SUBSTEPS, 3))
                     if "penetration_substep_m" in trace else None)
    return dict(coverage=coverage, tracking_accuracy=tracking, motion_smoothness=motion,
                physical_plausibility=dict(penetration=_penetration(depth, substep_depth), normal_contact=force),
                bimanual_coordination=coordination)


def _npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _precise(pose_error):
    position, rotation = pose_error["position_mm"], pose_error["rotation_deg"]
    ordered = (position["rms"], position["p95"], rotation["rms"], rotation["p95"])
    return all(value is not None and value <= limit for value, limit in zip(ordered, WINDOW_LIMITS, strict=True))


def _windows(files, horizon, reference, verified_file):
    cases = []
    for path in files:
        trace = _npz(verified_file(path))
        ids, coverage = _clock(trace, horizon)
        errors = _pose_error(trace["actual_object_pose"][1:], reference.object_pose_ref[ids[1:]])
        cases.append(dict(path=path.name, coverage=coverage, object_pose=errors,
                          precision_pass=bool(coverage["completed"] and _precise(errors))))
    if len(cases) != 6 or len({case["coverage"]["start_frame"] for case in cases}) != 6:
        raise ValueError("The frozen protocol requires six distinct fixed starts per horizon")
    return dict(completed=sum(case["coverage"]["completed"] for case in cases),
                precision_pass=sum(case["precision_pass"] for case in cases), planned_cases=len(cases), cases=cases)


def angular_velocity_scale_sensitivity(trace, reference, reward):
    """Re-score a fixed achieved state sequence after changing one R0 scale."""
    if reward["object_term_weights"] is not None:
        raise ValueError("The sensitivity requires the frozen product-form object term")
    ids = trace["frame_index"][1:]
    actual, goal = trace["actual_object_pose"][1:].astype(float), reference.object_pose_ref[ids]
    twist, target = trace["actual_object_twist"][1:].astype(float), reference.object_twist_ref[ids]
    other_error = (_norm(actual[:, :3] - goal[:, :3]) / reward["position_m"]
                   + np.deg2rad(_angle_deg(actual[:, 3:], goal[:, 3:])) / reward["rotation_rad"]
                   + _norm(twist[:, :3] - target[:, :3]) / reward["linear_velocity_m_s"])
    angular_error = _norm(twist[:, 3:] - target[:, 3:])
    baseline_scale = float(reward["angular_velocity_rad_s"])
    baseline = np.exp(-other_error - angular_error / baseline_scale)
    arms = []
    for scale in (.8 * baseline_scale, baseline_scale, 1.2 * baseline_scale):
        score = np.exp(-other_error - angular_error / scale)
        change = reward["object_weight"] * (score - baseline)
        arms.append(dict(scale_rad_s=scale, object_term_mean=float(score.mean()),
                         weighted_total_reward_delta_per_step_mean=float(change.mean()),
                         mean_abs_local_object_score_slope_per_rad_s=float(np.mean(score / scale))))
    return dict(status="OFFLINE_FIXED_TRACE", altered_field="angular_velocity_rad_s",
                post_reset_state_denominator=len(ids),
                controls="Saved deterministic physical states; no altered actions, dynamics, or learning",
                arms=arms)


def archived_ppo6000(repo):
    """Freeze the hashed, actual PPO6000 and paired zero Native runs."""
    from ..assets import load_object_asset
    from ..physics.contract import Layout
    from ..reference.cube1 import _fk, load_cube1_reference

    root = repo / "docs/bimanual_hoi_s0/v1d/evidence/cube1_formal_seed49_06000"
    folder = root / "evaluation/update_06000"
    hashes = _json(root / "sha256.json")
    used_digests = {}

    def verified_file(path):
        key = path.relative_to(repo).as_posix()
        actual = _sha(path)
        if actual != hashes.get(key):
            raise ValueError(f"Archive SHA-256 mismatch: {key}")
        used_digests[key] = actual
        return path

    review = _json(verified_file(folder / "review.json"))
    checkpoint = repo / "models/bimanual_hoi_s0/cube1_v1d_seed49_update_006000.pt"
    checkpoint_sha = _sha(checkpoint)
    if checkpoint_sha != review["checkpoint_sha256"] or review["update"] != 6000:
        raise ValueError("Checkpoint does not identify the frozen PPO6000")
    native_model = load_object_asset("cube1").load_model()
    library = repo / "data/hoi/processed/cube1_1085186d_000165_000543"
    reference, provenance = load_cube1_reference(library, native_model)
    trace = _npz(verified_file(folder / "native_full_ppo.npz"))
    contact_evidence = _npz(verified_file(folder / "contact_audit.npz"))
    actual_points, _ = _fk(Layout(native_model), trace["actual_finger_q"], trace["actual_wrist_pose"],
                           trace["actual_object_pose"])
    metrics = evaluate_trace(trace, reference, planned=reference.control_intervals,
                             contact_evidence=contact_evidence, actual_hand_points=actual_points)
    coverage = metrics["coverage"]
    if not (coverage["completed"] and coverage["start_frame"] == 0 and coverage["terminal_counts"]["reference_end"]):
        raise ValueError("The frozen full-reference run is incomplete")
    if not np.allclose(contact_evidence["timestamps"], reference.timestamps[trace["frame_index"][1:]],
                       rtol=0, atol=1e-12):
        raise ValueError("500 Hz audit is not aligned with reference time")
    one = _windows(sorted(folder.glob("native_[0-9][0-9][0-9][0-9]_ppo.npz")), 50, reference, verified_file)
    three = _windows(sorted(folder.glob("native_3s_????_ppo.npz")), 150, reference, verified_file)
    zero = _npz(verified_file(folder / "native_full_zero.npz"))
    zero_ids, zero_coverage = _clock(zero, reference.control_intervals)
    matched = len(zero_ids) - 1
    if not matched or not np.array_equal(zero_ids, trace["frame_index"][:matched + 1]):
        raise ValueError("Paired zero archive does not share the initial PPO frame sequence")
    initial_fields = ("actual_finger_q", "actual_wrist_pose", "actual_wrist_twist",
                      "actual_object_pose", "actual_object_twist")
    maximum_initial_state_delta = {field: float(np.max(np.abs(trace[field][0] - zero[field][0])))
                                   for field in initial_fields}
    if max(maximum_initial_state_delta.values()) > 1e-6 or np.any(zero["bounded_action"]):
        raise ValueError("Paired zero archive differs in starting pose, velocity or zero action")
    target = reference.object_pose_ref[zero_ids[1:]]
    metrics["bimanual_coordination"]["residual_action_dependence"] = dict(
        condition="Same reference-frame-zero physical initial state and 1g; full learned residual versus zero",
        matched_control_intervals=matched, maximum_initial_state_component_delta=maximum_initial_state_delta,
        zero_coverage=zero_coverage, ppo_object_pose=_pose_error(trace["actual_object_pose"][1:matched + 1], target),
        zero_object_pose=_pose_error(zero["actual_object_pose"][1:], target),
        per_hand_head_effect=None)
    return dict(
        schema="dexgym.s0.physical_metrics.v1", source_status="ARCHIVED_MEASURED_NATIVE",
        checkpoint_update=6000, checkpoint_sha256=checkpoint_sha, native_traces_sha256=used_digests,
        model_keypoint_method="Native MuJoCo position FK on archived q and wrist pose, no physics advancement",
        reference=provenance, control_rate_hz=1 / CONTROL_DT, physics_rate_hz=1 / PHYSICS_DT,
        fixed_starts={"1s": one, "3s": three}, **metrics,
        r0_offline_sensitivity=angular_velocity_scale_sensitivity(trace, reference, review["reward"]),
        unavailable={
            "penetration_p50_p95_and_exact_time_at_500hz": "Only a maximum per 50 Hz interval and channel was stored",
            "physical_support_roles": "Need each hand's signed vertical force and object weight balance",
            "excessive_squeeze": "Normal load sums omit opposing force directions and contact-pair lever geometry",
            "raw_contact_wrench_vector": "PPO6000 audit stores scalar torque projected on the target spin axis",
            "contact_intent_or_force_ground_truth": "The reference supplies only geometry",
            "per_hand_or_head_action_causality": "The frozen archive has a whole-action zero pair only",
            "trained_r0_sensitivity": "Offline re-scoring holds actual trajectory and actions fixed",
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = archived_ppo6000(args.repo.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
