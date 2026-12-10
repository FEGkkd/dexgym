"""Independent, deterministic V1-D comparison with contiguous physical traces."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import traceback

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .assets.object_assets import REMOTE_CONTROL_SCENE_SHA256
from .env import CommandInfeasible, EnvConfig, REFERENCE_PATH, TrackingEnv
from .mdp import hand_object_penetration_failure, reset_history, reset_progress
from .physics.wrist_control import CONTROL_DT, SUBSTEPS, xyzw_to_wxyz
from .ppo_train import load_checkpoint_models, to_observation


FULL_HORIZON = 1232
TARGETS = {
    "position_rmse_mm": 15., "rotation_rmse_deg": 15.,
    "position_p95_mm": 30., "rotation_p95_deg": 30.,
}


def tensor_value(tensor):
    return tensor[0].detach().cpu().numpy().copy()


def finite_scalar(value):
    return float(value) if np.isfinite(float(value)) else None


def physics_time(env):
    if env.device.type == "cpu":
        return float(env.batch.physics.data[0].time)
    import warp as wp

    return float(wp.to_torch(env.batch.data.time)[0])


def relative_pose(anchor, target):
    """Target in anchor coordinates; arrays have matching frame/hand dimensions."""
    shape = anchor.shape
    anchor, target = anchor.reshape(-1, 7), np.broadcast_to(target, shape).reshape(-1, 7)
    inverse = Rotation.from_quat(anchor[:, 3:]).inv()
    translation = inverse.apply(target[:, :3] - anchor[:, :3])
    rotation = (inverse * Rotation.from_quat(target[:, 3:])).as_quat()
    return np.concatenate((translation, rotation), axis=-1).reshape(shape)


def angular_error(actual, reference):
    return (Rotation.from_quat(actual) * Rotation.from_quat(reference).inv()).magnitude()


def geometry_depth(env, frame, object_pose):
    """Check a proposed initial pose using a separate Native collision query."""
    layout, reference = env.batch.layout, env.reference
    data = mujoco.MjData(env.model)
    data.qpos[layout.finger_qpos] = reference.q_ref[frame]
    data.qpos[layout.wrist_qpos] = xyzw_to_wxyz(reference.wrist_pose_ref[frame])
    data.qpos[layout.object_qpos] = xyzw_to_wxyz(object_pose)
    mujoco.mj_forward(env.model, data)
    return max((max(0.0, -float(c.dist)) for c in data.contact), default=0.0)


def legal_perturbations(env, frame, max_depth=.002):
    """Pick fixed, nontrivial translation and rotation cases from audited candidates."""
    nominal = env.reference.object_pose_ref[frame]
    audit = {}
    selected = {}
    for kind, amplitudes in (("translation", (.003, .002, .005)), ("rotation", (3., 2., 5.))):
        candidates = []
        for value in amplitudes:
            for axis in np.eye(3):
                for sign in (1., -1.):
                    offset = axis * sign * value
                    pose = nominal.copy()
                    if kind == "translation":
                        pose[:3] += offset
                    else:
                        pose[3:] = (Rotation.from_rotvec(np.deg2rad(offset)) * Rotation.from_quat(pose[3:])).as_quat()
                    depth = geometry_depth(env, frame, pose)
                    row = dict(world_offset=offset.tolist(), initial_object_pose=pose.tolist(), depth_m=depth,
                               legal=bool(np.isfinite(depth) and depth <= max_depth))
                    candidates.append(row)
        audit[kind] = dict(unit="m" if kind == "translation" else "deg_axis_angle", candidates=candidates,
                           selected=next((row for row in candidates if row["legal"]), None))
        if audit[kind]["selected"] is not None:
            selected[kind] = np.asarray(audit[kind]["selected"]["initial_object_pose"])
    return selected, dict(max_initial_penetration_m=max_depth, by_kind=audit)


def initialize_case(env, frame, initial_object_pose=None):
    """Reset every world exactly once per episode. No state writes in the rollout."""
    if initial_object_pose is None:
        return env.reset(frames=frame)
    if frame not in env.starts.detach().cpu().tolist() or geometry_depth(env, frame, initial_object_pose) > .002:
        raise ValueError("Perturbation failed qualification at the reset boundary")
    index = torch.tensor([frame], dtype=torch.long, device=env.device)
    mask = torch.ones(1, dtype=torch.bool, device=env.device)
    pose = torch.as_tensor(initial_object_pose, dtype=torch.float32, device=env.device).unsqueeze(0)
    fields = env.ref
    with env.batch.stream():
        if getattr(env, "domain", None) is not None:
            env.domain.reset(env, mask)
        env.batch.reset(mask, fields["q_ref"][index], fields["qd_ref"][index], fields["wrist_pose_ref"][index],
                        fields["wrist_twist_ref"][index], pose, fields["object_twist_ref"][index])
        env._state = env.batch.state()
        env.progress = reset_progress(index)
        env.history = reset_history(env._state)
        if getattr(env, "perception", None) is not None:
            seeds = torch.randint(1 << 24, (1,), generator=env.rng, device=env.device)
            env.perception_state = env.perception.reset(None, mask, seeds, env._state)
        return env._observation()


def state_row(state, frame, time):
    return dict(frame_index=frame, physical_time_s=time, actual_finger_q=tensor_value(state.finger_q),
                actual_wrist_pose=tensor_value(state.wrist_pose), actual_wrist_twist=tensor_value(state.wrist_twist),
                actual_object_pose=tensor_value(state.object_pose), actual_object_twist=tensor_value(state.object_twist))


def physical_case(env, frame, horizon, actor=None, *, ablation=None, initial_object_pose=None,
                  record_reward_terms=False):
    obs = initialize_case(env, frame, initial_object_pose)
    gravity = tensor_value(env.batch.gravity())
    if not np.allclose(gravity, (0., 0., -9.81 * env.config.gravity), rtol=0., atol=1e-6):
        raise ValueError("Solver gravity does not match the evaluation protocol")
    rows = [state_row(env._state, frame, physics_time(env))]
    steps = []
    failure = None
    initial_action = None
    with torch.inference_mode():
        for offset in range(1, horizon + 1):
            try:
                action = (torch.zeros(1, 52, device=env.device) if actor is None else actor(to_observation(obs)))
                action = action.clone()
                if ablation == "wrist":
                    action[:, 40:] = 0
                if ablation == "fingers":
                    action[:, :40] = 0
                if initial_action is None:
                    initial_action = tensor_value(action)
                step = env.step(action, auto_reset=False)
                state_index = int(step.transition.progress.cursor[0])
                if state_index != frame + offset:
                    raise RuntimeError(f"Cursor {state_index} did not consume control interval {frame + offset}")
                metrics = dict(
                    sampled_action=tensor_value(step.action.raw_action), bounded_action=tensor_value(step.action.bounded_action),
                    requested_wrist_pose=tensor_value(step.action.requested.wrist_pose),
                    requested_finger_q=tensor_value(step.action.requested.finger_q),
                    issued_wrist_pose=tensor_value(step.action.issued.wrist_pose),
                    issued_finger_q=tensor_value(step.action.issued.finger_q),
                    contact_fraction=tensor_value(step.contacts.fraction), contact_peak_normal_n=tensor_value(step.contacts.peak_normal_force),
                    penetration_m=np.asarray([float(step.contacts.object_penetration[0]),
                                              float(step.contacts.self_penetration[0]), float(step.contacts.cross_penetration[0])]),
                    reward=float(step.reward.total[0]), dropped=bool(step.dropped[0]),
                    numerical_failure=bool(step.transition.numerical_failure[0]), overflow=bool(step.contacts.overflow[0]),
                    failure=bool(step.transition.failure[0]), reference_end=bool(step.transition.reference_end[0]),
                    truncated=bool(step.transition.truncated[0]),
                )
                if record_reward_terms:
                    metrics["reward_object_tracking"] = float(step.reward.object_tracking[0])
                    metrics["reward_hand_tracking"] = float(step.reward.hand_tracking[0])
                    metrics.update({f"reward_cost_{key}": float(value[0])
                                    for key, value in step.reward.regularizers.items()})
                substep_depth = getattr(env.batch, "penetration_substep_m", None)
                if substep_depth is not None:
                    metrics["penetration_substep_m"] = tensor_value(substep_depth)
                rows.append(state_row(step.state, state_index, physics_time(env)))
                steps.append(metrics)
                obs = step.observation
                if metrics["failure"]:
                    failure = dict(frame_index=state_index, reference_time_s=float(env.reference.timestamps[state_index]),
                                   dropped=metrics["dropped"], numerical_failure=metrics["numerical_failure"],
                                   overflow=metrics["overflow"], position_error_m=finite_scalar(step.error[0][0]),
                                   rotation_error_deg=finite_scalar(float(step.error[1][0]) * 180 / np.pi),
                                   position_failure_steps=int(step.transition.progress.position_failure_steps[0]),
                                   rotation_failure_steps=int(step.transition.progress.rotation_failure_steps[0]),
                                   abnormal_penetration=bool(env.config.termination.terminate_on_penetration and
                                                             metrics["penetration_m"].max() > env.config.termination.abnormal_collision_m))
                    if env.config.termination.hand_object_penetration_m is not None:
                        failure["hand_object_penetration"] = bool(
                            hand_object_penetration_failure(step.contacts, env.config.termination)[0])
                        failure["hand_object_peak_penetration_mm"] = float(metrics["penetration_m"][0]) * 1000
                        if substep_depth is not None and failure["hand_object_penetration"]:
                            solved_depth = substep_depth[0, :, 0]
                            threshold = env.config.termination.hand_object_penetration_m
                            violations = torch.nonzero(solved_depth > threshold).flatten()
                            if len(violations):
                                first = int(violations[0])
                                failure["first_hand_object_violation_substep"] = first
                                failure["first_hand_object_violation_time_s"] = (
                                    rows[-2]["physical_time_s"] + first * CONTROL_DT / SUBSTEPS
                                )
                if bool(step.transition.done[0]):
                    break
            except CommandInfeasible as error:
                failure = dict(frame_index=frame + offset, reference_time_s=float(env.reference.timestamps[frame + offset]),
                               command_infeasible=True, numerical_failure=False, exception=str(error))
                break
            except (RuntimeError, FloatingPointError) as error:
                failure = dict(frame_index=frame + offset, reference_time_s=float(env.reference.timestamps[frame + offset]),
                               numerical_failure=True, exception=str(error), traceback=traceback.format_exc())
                break
    trace = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    if steps:
        trace.update({key: np.asarray([step[key] for step in steps]) for key in steps[0]})
    trace.update(trace_reference_indices=np.arange(frame, frame + horizon + 1),
                 gravity_g=np.asarray(env.config.gravity), gravity_vector_m_s2=gravity,
                 initial_object_pose=trace["actual_object_pose"][0])
    report = summarize(trace, env.reference, horizon, failure)
    report["gravity_vector_m_s2"] = gravity.tolist()
    return trace, report, initial_action


def distribution(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return dict(finite_samples=int(finite.size), samples=int(values.size),
                rms=float(np.sqrt(np.mean(finite**2))) if len(finite) else None,
                p95=float(np.percentile(finite, 95)) if len(finite) else None,
                maximum=float(np.max(finite)) if len(finite) else None)


def summarize(trace, reference, horizon, failure=None):
    solved = len(trace["frame_index"]) - 1
    frame = int(trace["frame_index"][0])
    clocks = trace["physical_time_s"] - trace["physical_time_s"][0]
    clock_error = finite_scalar(np.abs(clocks - np.arange(solved + 1) * CONTROL_DT).max())
    complete = solved == horizon and failure is None
    report = dict(
        start_frame=frame, planned_control_intervals=horizon, observed_control_intervals=solved,
        reference_coverage=solved / horizon, complete=complete, actual_duration_s=finite_scalar(clocks[-1]),
        measured_clock_max_error_s=clock_error, physics_steps_expected_at_observed_coverage=solved * SUBSTEPS,
        physics_steps_from_clock=round(clocks[-1] * SUBSTEPS / CONTROL_DT) if np.isfinite(clocks[-1]) else None,
        clock_discontinuities=int(np.count_nonzero(~np.isclose(np.diff(clocks), CONTROL_DT, atol=2e-5, rtol=0.))),
        mid_episode_resets=int(np.count_nonzero(np.diff(clocks) <= 0.)), offset_from_reference_at_reset_m=float(np.linalg.norm(
            trace["actual_object_pose"][0, :3] - reference.object_pose_ref[frame, :3])),
        unexpected_drops=int(bool(np.asarray(trace.get("dropped", False)).any())), failure=failure,
        numerical_failure=bool((failure and failure.get("numerical_failure", False)) or
                               np.asarray(trace.get("numerical_failure", False)).any()),
        full_time_metrics=None, observed_time_metrics=None, qualification_thresholds=TARGETS,
        tracking_gate_pass=False, qualified_full_motion=False,
    )
    all_indices = trace["frame_index"]
    actual_obj_all = trace["actual_object_pose"]
    target_obj_all = reference.object_pose_ref[all_indices]
    trace["position_mm"] = np.linalg.norm(actual_obj_all[:, :3] - target_obj_all[:, :3], axis=-1) * 1000
    valid_quat = np.isfinite(actual_obj_all[:, 3:]).all(-1) & (np.linalg.norm(actual_obj_all[:, 3:], axis=-1) > 0.)
    trace["rotation_deg"] = np.full(len(all_indices), np.nan)
    trace["rotation_deg"][valid_quat] = np.rad2deg(angular_error(actual_obj_all[valid_quat, 3:], target_obj_all[valid_quat, 3:]))
    original_wrist = reference.wrist_pose_ref[all_indices]
    trace["wrist_command_residual_mm"] = np.r_[np.zeros((1, 2)), np.linalg.norm(
        np.asarray(trace.get("issued_wrist_pose", np.empty((0, 2, 7))))[..., :3] - original_wrist[1:, :, :3], axis=-1) * 1000]
    if solved == 0:
        return report
    issued = trace["issued_wrist_pose"][..., 3:].reshape(-1, 4)
    valid_issued = np.isfinite(issued).all(-1) & (np.linalg.norm(issued, axis=-1) > 0)
    command_rotation_error = np.full(len(issued), np.nan)
    command_rotation_error[valid_issued] = np.rad2deg(angular_error(
        issued[valid_issued], original_wrist[1:, :, 3:].reshape(-1, 4)[valid_issued]))
    trace["wrist_command_residual_deg"] = np.r_[np.zeros((1, 2)), command_rotation_error.reshape(-1, 2)]
    finite = np.isfinite(trace["position_mm"][1:]) & np.isfinite(trace["rotation_deg"][1:])
    report["nonfinite_error_intervals"] = int((~finite).sum())
    if not finite.any():
        return report
    ids = all_indices[1:][finite]
    actual_obj = actual_obj_all[1:][finite]
    target_obj = target_obj_all[1:][finite]
    wrist = trace["actual_wrist_pose"][1:][finite]
    target_wrist = reference.wrist_pose_ref[ids]
    twist = trace["actual_object_twist"][1:][finite]
    target_twist = reference.object_twist_ref[ids]
    finite_state = all(np.isfinite(x).all() for x in (wrist, actual_obj, twist))
    if not finite_state:
        return report
    obj_relative = relative_pose(wrist, actual_obj[:, None, :])
    target_relative = relative_pose(target_wrist, target_obj[:, None, :])
    pair = relative_pose(wrist[:, 0], wrist[:, 1])
    target_pair = relative_pose(target_wrist[:, 0], target_wrist[:, 1])
    pose_metrics = dict(position_mm=distribution(trace["position_mm"][1:][finite]),
                        rotation_deg=distribution(trace["rotation_deg"][1:][finite]),
                        linear_velocity_error_m_s=distribution(np.linalg.norm(twist[:, :3] - target_twist[:, :3], axis=-1)),
                        angular_velocity_error_rad_s=distribution(np.linalg.norm(twist[:, 3:] - target_twist[:, 3:], axis=-1)),
                        cumulative_rotation_deg=float(np.rad2deg(angular_error(
                            actual_obj_all[1:, 3:][valid_quat[1:] & valid_quat[:-1]],
                            actual_obj_all[:-1, 3:][valid_quat[1:] & valid_quat[:-1]])).sum()),
                        target_cumulative_rotation_deg=float(np.rad2deg(angular_error(target_obj_all[1:, 3:],
                                                                                       target_obj_all[:-1, 3:])).sum()),
                        wrist_pair_position_mm=distribution(np.linalg.norm(pair[:, :3] - target_pair[:, :3], axis=-1) * 1000),
                        wrist_pair_rotation_deg=distribution(np.rad2deg(angular_error(pair[:, 3:], target_pair[:, 3:]))),
                        object_relative_wrist_position_mm=distribution(np.linalg.norm(obj_relative[..., :3] - target_relative[..., :3], axis=-1) * 1000),
                        object_relative_wrist_rotation_deg=distribution(np.rad2deg(angular_error(obj_relative[..., 3:].reshape(-1, 4),
                                                                                                target_relative[..., 3:].reshape(-1, 4)))))
    contact = trace["contact_fraction"] > 0
    forces = trace["contact_peak_normal_n"]
    metrics = dict(
        object=pose_metrics, contact_active_fraction=contact.mean(axis=0).tolist(), contact_switch_count=np.count_nonzero(
            np.diff(contact.astype(np.int8), axis=0), axis=0).tolist(), positive_peak_normal_force_n=distribution(
                forces[forces > 0]) if (forces > 0).any() else None,
        max_penetration_mm={name: distribution(1000 * trace["penetration_m"][:, index])["maximum"]
                            for index, name in enumerate(("hand_object", "self", "cross_hand"))},
        wrist_command_residual_mm=distribution(trace["wrist_command_residual_mm"][1:]),
        wrist_command_residual_deg=distribution(trace["wrist_command_residual_deg"][1:]),
        wrist_tracking_by_side={side: dict(position_mm=distribution(np.linalg.norm(wrist[:, j, :3] - target_wrist[:, j, :3], axis=-1) * 1000),
                                           rotation_deg=distribution(np.rad2deg(angular_error(wrist[:, j, 3:], target_wrist[:, j, 3:]))),
                                           finger_angle_error_rad=distribution(trace["actual_finger_q"][1:][finite, j * 20:(j + 1) * 20]
                                                                               - reference.q_ref[ids, j * 20:(j + 1) * 20]))
                                for j, side in enumerate(("left", "right"))},
        bounded_action_saturation=float(np.mean(np.abs(trace["bounded_action"]) >= .999)),
    )
    report["observed_time_metrics"] = metrics
    if complete and finite.all():
        report["full_time_metrics"] = metrics
    p, r = pose_metrics["position_mm"], pose_metrics["rotation_deg"]
    report["tracking_gate_pass"] = bool(complete and finite.all() and not report["unexpected_drops"] and not report["numerical_failure"]
                                         and clock_error is not None and clock_error <= .01 and not report["clock_discontinuities"]
                                         and p["rms"] <= TARGETS["position_rmse_mm"]
                                         and r["rms"] <= TARGETS["rotation_rmse_deg"] and p["p95"] <= TARGETS["position_p95_mm"]
                                         and r["p95"] <= TARGETS["rotation_p95_deg"])
    full_horizon = getattr(reference, "control_intervals", FULL_HORIZON)
    report["qualified_full_motion"] = bool(report["tracking_gate_pass"] and frame == 0 and horizon == full_horizon
                                           and float(trace["gravity_g"]) == 1.0)
    return report


def kinematic_trace(reference, frame, horizon):
    idx = np.arange(frame, frame + horizon + 1)
    return dict(frame_index=idx, trace_reference_indices=idx, physical_time_s=np.arange(horizon + 1) * CONTROL_DT,
                actual_finger_q=reference.q_ref[idx], actual_wrist_pose=reference.wrist_pose_ref[idx],
                actual_object_pose=reference.object_pose_ref[idx], actual_hand_points=reference.hand_points_human[idx],
                gravity_g=np.asarray(np.nan))


def compare_traces(before, after, before_report, after_report):
    result = dict(control_intervals_delta=after_report["observed_control_intervals"] - before_report["observed_control_intervals"],
                  unexpected_drop_delta=after_report["unexpected_drops"] - before_report["unexpected_drops"],
                  matched_observed_intervals=0, matched_position_rmse_improvement_mm=None,
                  matched_rotation_rmse_improvement_deg=None)
    length = min(len(before["frame_index"]), len(after["frame_index"]))
    if not np.array_equal(before["frame_index"][:length], after["frame_index"][:length]):
        raise ValueError("Matched comparisons require identical reference frames")
    if length <= 1:
        return result
    finite = np.logical_and.reduce([np.isfinite(trace[key][1:length]) for trace in (before, after)
                                    for key in ("position_mm", "rotation_deg")])
    result["matched_observed_intervals"] = int(finite.sum())
    if finite.any():
        for channel, name in (("position_mm", "matched_position_rmse_improvement_mm"),
                              ("rotation_deg", "matched_rotation_rmse_improvement_deg")):
            result[name] = float(np.sqrt(np.mean(before[channel][1:length][finite]**2))
                                 - np.sqrt(np.mean(after[channel][1:length][finite]**2)))
    return result


def qualified_starts(qualification, reference_path, device, horizon):
    report = json.loads(Path(qualification).read_text(encoding="utf-8"))
    backend = "native" if torch.device(device).type == "cpu" else "warp"
    result = report.get(backend)
    digest = sha256(Path(reference_path).read_bytes()).hexdigest()
    if not result or result.get("status") != "PASS" or result.get("reference_sha256") != digest:
        raise ValueError(f"Missing successful {backend} RSI qualification for this exact reference")
    indices = np.asarray(result["eligible_start_ids_by_control_horizon"].get(str(horizon), []))
    if indices.ndim != 1 or not len(indices) or indices.dtype.kind not in "iu":
        raise ValueError(f"No qualified RSI start indices for horizon {horizon}")
    return indices


def prepare_evaluation(args):
    indices = qualified_starts(args.qualification, args.reference, args.device, args.horizon)
    env = TrackingEnv(EnvConfig(num_envs=1, device=args.device, horizon=args.horizon, gravity=args.gravity,
                                seed=args.seed, contacts_per_world=args.contacts_per_world,
                                constraints_per_world=args.constraints_per_world),
                      reference_path=args.reference, qualified_frames=indices)
    actor, asset = None, None
    if args.checkpoint is not None:
        actor, _, asset = load_checkpoint_models(args.checkpoint, env.device)
        if asset["reference_sha256"] != env.reference.sha256:
            raise ValueError("The checkpoint was trained with a different reference")
    return env, actor, asset, indices


def evaluate(args):
    env, actor, asset, indices = prepare_evaluation(args)
    if args.start not in indices:
        raise ValueError(f"Frame {args.start} is not qualified for horizon {args.horizon}")
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "e0_kinematic.npz", **kinematic_trace(env.reference, args.start, args.horizon))
    perturbations, audit = legal_perturbations(env, args.start) if args.suite and actor is not None else ({}, None)
    cases = [("e1_zero", None, None, None)]
    if actor is not None:
        cases.append(("e2_policy", actor, None, None))
        if args.suite:
            cases.extend((("e2_no_wrist", actor, "wrist", None), ("e2_no_fingers", actor, "fingers", None)))
            for kind, pose in perturbations.items():
                cases.extend(((f"e3_{kind}_zero", None, None, pose), (f"e3_{kind}_policy", actor, None, pose)))
    reports, traces, actions = {}, {}, {}
    for name, policy, ablation, pose in cases:
        trace, summary, action = physical_case(env, args.start, args.horizon, policy, ablation=ablation, initial_object_pose=pose)
        summary["trace"] = name + ".npz"
        summary["ablation"] = ablation
        np.savez_compressed(args.output / summary["trace"], **trace)
        reports[name], traces[name], actions[name] = summary, trace, action
        print(f"[D7] {name}: {summary['observed_control_intervals']}/{args.horizon} control intervals", flush=True)
    pairs = [("e1_zero", "e2_policy")] if actor is not None else []
    pairs.extend((f"e3_{kind}_zero", f"e3_{kind}_policy") for kind in perturbations)
    comparisons = {after: compare_traces(traces[before], traces[after], reports[before], reports[after])
                   for before, after in pairs}
    for kind in perturbations:
        key = f"e3_{kind}_policy"
        if actions["e2_policy"] is not None and actions[key] is not None:
            comparisons[key]["initial_action_rms_change_same_goal"] = finite_scalar(np.sqrt(np.mean((
                actions[key] - actions["e2_policy"])**2)))
    result = dict(stage_id="D7", env_config=asdict(env.config), reference_sha256=env.reference.sha256,
                  asset_scene_sha256=REMOTE_CONTROL_SCENE_SHA256, requested_start_frame=args.start,
                  checkpoint_sha256=sha256(args.checkpoint.read_bytes()).hexdigest() if asset is not None else None,
                  checkpoint_update=asset["update"] if asset is not None else None,
                  e0=dict(trace="e0_kinematic.npz", physical=False), cases=reports, paired_comparisons=comparisons,
                  perturbation_geometry=audit, policy_tracking_gate=bool(reports.get("e2_policy", {}).get("qualified_full_motion")))
    (args.output / "policy_evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def evaluate_windows(args):
    """One frozen set of RSI starts can be reused across successive checkpoints."""
    if args.checkpoint is None or args.suite:
        raise ValueError("Fixed-window evaluation requires a checkpoint and runs only the matched zero and PPO pair")
    starts = args.fixed_starts
    if len(starts) != len(set(starts)):
        raise ValueError("Fixed starts must be unique so the completion denominator is meaningful")
    env, actor, asset, allowed = prepare_evaluation(args)
    eligible = [i for i in starts if i in allowed]
    skipped = [dict(start_frame=i, reason="not physically qualified for requested horizon") for i in starts if i not in allowed]
    args.output.mkdir(parents=True, exist_ok=False)
    windows = []
    for start in eligible:
        traces, reports = {}, {}
        for mode, controls in (("zero", None), ("policy", actor)):
            trace, report, _ = physical_case(env, start, args.horizon, controls)
            name = f"frame_{start:04d}_{mode}.npz"
            report["trace"] = name
            np.savez_compressed(args.output / name, **trace)
            traces[mode], reports[mode] = trace, report
        comparison = compare_traces(traces["zero"], traces["policy"], reports["zero"], reports["policy"])
        windows.append(dict(start_frame=start, **reports, matched=comparison))
        print(f"[D6 windows] {start:04d}: zero {reports['zero']['observed_control_intervals']}/{args.horizon}, "
              f"policy {reports['policy']['observed_control_intervals']}/{args.horizon}", flush=True)
    policy_completed = sum(row["policy"]["complete"] for row in windows)
    policy_valid = all(not row["policy"]["numerical_failure"] and not row["policy"]["clock_discontinuities"] for row in windows)
    matched_positions = [row["matched"]["matched_position_rmse_improvement_mm"] for row in windows
                         if row["matched"]["matched_position_rmse_improvement_mm"] is not None]
    matched_rotations = [row["matched"]["matched_rotation_rmse_improvement_deg"] for row in windows
                         if row["matched"]["matched_rotation_rmse_improvement_deg"] is not None]
    passed = sum(row["policy"]["tracking_gate_pass"] for row in windows)
    result = dict(stage_id="D6", reference_sha256=env.reference.sha256, asset_scene_sha256=REMOTE_CONTROL_SCENE_SHA256,
                  checkpoint_sha256=sha256(args.checkpoint.read_bytes()).hexdigest(), checkpoint_update=asset["update"],
                  horizon=args.horizon, env_config=asdict(env.config), fixed_starts=starts, windows=windows,
                  attempted_starts=eligible, skipped_starts=skipped, skipped_windows=len(skipped),
                  completed_by_policy=policy_completed, completed_by_zero=sum(row["zero"]["complete"] for row in windows),
                  successful_by_policy=passed, successful_by_zero=sum(row["zero"]["tracking_gate_pass"] for row in windows),
                  evaluated_windows=len(windows), policy_numerically_valid=policy_valid if windows else None,
                  policy_unexpected_drops=sum(row["policy"]["unexpected_drops"] for row in windows),
                  mean_matched_position_rmse_improvement_mm=float(np.mean(matched_positions)) if matched_positions else None,
                  mean_matched_rotation_rmse_improvement_deg=float(np.mean(matched_rotations)) if matched_rotations else None,
                  completion_fraction=policy_completed / len(windows) if windows else None,
                  tracking_success_fraction=passed / len(windows) if windows else None,
                  requested_window_success_fraction=passed / len(starts),
                  completion_gate_80pct=bool(windows and policy_valid and policy_completed / len(windows) >= .8))
    (args.output / "curriculum_evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, default=REFERENCE_PATH)
    p.add_argument("--qualification", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--horizon", type=int, default=FULL_HORIZON)
    p.add_argument("--gravity", type=float, default=1.)
    p.add_argument("--seed", type=int, default=49)
    p.add_argument("--contacts-per-world", type=int, default=128)
    p.add_argument("--constraints-per-world", type=int, default=512)
    p.add_argument("--suite", action="store_true", help="Also run two perturbation pairs and both head ablations")
    p.add_argument("--fixed-starts", nargs="+", type=int, help="Run paired physical curriculum windows using fixed reference indices")
    args = p.parse_args()
    (evaluate_windows if args.fixed_starts is not None else evaluate)(args)


if __name__ == "__main__":
    main()
