#!/usr/bin/env python3
"""Build a causal, swept 54-axis engineering target candidate from signed ROOT05 inputs."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import monotonic_ns
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from audit_signed_training_model import bridge_metrics
from check_dcr009_frames import coordinate_table, pose
from dexgym.tasks.direct.wholebody_s05.hmb_reader import HMBReader, SIMULATED
from dexgym.tasks.direct.wholebody_s05.p02 import oracle
from dexgym.tasks.direct.wholebody_s05.v1.rmb.home_anchored_intent import lock_registered_start
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha, write_json
from dexgym.tasks.direct.wholebody_s05.v1.task.physics import ServoProfile, signature
from functional_hand_intent_candidate import (
    GEOMETRY_SHA, WINDOW_SHA, FunctionalFit, HandIntent, certify, finite_margin, read_archive,
)
from hmb_cohort import IDENTITIES
from replay_home_anchored_pilot import read_frames
from summarize_teleop_parity_hand_slices import (
    PERIOD_NS, ROOT, SIDES, STATIC, from_input, jsonl, margin, rapid_runs, stable_runs,
)
from swept_live_guard import EXACT_MODEL_RECEIPT_SHA, LIVE_SHA, SIGNED_SHA, Reason, verified_robot
from swept_live_guard_v2 import SweptEnvelopeV2


SCHEMA = "s05.rmb.dynamic_functional_intent_diagnostic.v1"
SPEED_RAD_S = np.array([1.35] * 14 + [5.] * 40)
MAX_HAND_FIT_EVALUATIONS = 10
PROOF_BUDGET_NS = 100_000_000
CLOCK_TOLERANCE_NS = 2_000
ARM_START_POSITION_M = .010
ARM_START_ROTATION_RAD = np.deg2rad(5.)
WRIST_FIELDS = ("tick_ns", "hmb_source_index", "raw_tracker", "raw_tracker_mask", "registered", "registered_mask")


def restored_wrist_pair(values):
    """Restore a proper matrix from quantized, independently audited float32 pose storage."""
    values = np.asarray(values, dtype=float).copy()
    r = values[:, :3, :3]
    if (values.shape != (2, 4, 4) or not np.isfinite(values).all()
            or not np.array_equal(values[:, 3], [[0, 0, 0, 1]] * 2)
            or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), rtol=0, atol=3e-7)
            or not np.allclose(np.linalg.det(r), 1., rtol=0, atol=3e-7)):
        raise ValueError("Invalid archived registered wrist matrix")
    values[:, :3, :3] = Rotation.from_matrix(r).as_matrix()
    return values


def wrist_rows(directory, receipt, hmb):
    for part in receipt["partitions"]:
        arrays = {}
        for name in WRIST_FIELDS:
            path = directory / part["directory"] / (name + ".npy")
            field = part["arrays"][name]
            if file_sha(path) != field["sha256"]:
                raise ValueError(f"Original Tracker or identity field differs: {path}")
            arrays[name] = np.load(path, allow_pickle=False)
            if list(arrays[name].shape) != field["shape"]:
                raise ValueError(f"Source field shape differs: {path}")
        data, meta, _, _ = hmb.read(part["partition"])
        if not np.array_equal(data["tick_ns"], arrays["tick_ns"]):
            raise ValueError("Wrist diagnostic and signed HMB clocks differ")
        for i in range(len(arrays["tick_ns"])):
            raw = arrays["raw_tracker"][i].tolist() if arrays["raw_tracker_mask"][i] else None
            registered = arrays["registered"][i].tolist() if arrays["registered_mask"][i] else None
            versions = {
                field: [meta["dictionary"][field][index] for index in data[field][i, :4]]
                for field in ("clock_generation", "calibration_id", "topology_id")
            } if data["joint_valid"][i] else None
            yield (part["partition"], i, int(arrays["tick_ns"][i])), raw, registered, (
                arrays["hmb_source_index"][i].tolist()), versions, int(data["segment_id"][i])


def select_relative(wrists):
    positions = wrists[:, :3, 3]
    return {"positions_m": positions.tolist(), "rotations": wrists[:, :3, :3].tolist(),
            "midpoint_m": positions.mean(axis=0).tolist(),
            "separation_m": float(np.linalg.norm(positions[1] - positions[0])),
            "left_from_right": (np.linalg.inv(wrists[0]) @ wrists[1]).tolist()}


def fk_evidence(geometry, goals, target_wrist):
    wrists = np.stack([pose(p, r) for p, r in zip(geometry.wrists, geometry.rotations, strict=True)])
    actual = select_relative(wrists)
    if target_wrist is not None:
        target = select_relative(target_wrist)
        relative = np.asarray(actual["left_from_right"]) - np.asarray(target["left_from_right"])
        actual["tracking_error"] = {
            "position_m": np.linalg.norm(wrists[:, :3, 3] - target_wrist[:, :3, 3], axis=-1).tolist(),
            "rotation_rad": Rotation.from_matrix(target_wrist[:, :3, :3].transpose(0, 2, 1)
                                                  @ wrists[:, :3, :3]).magnitude().tolist(),
            "midpoint_m": float(np.linalg.norm(np.asarray(actual["midpoint_m"]) - target["midpoint_m"])),
            "separation_m": abs(actual["separation_m"] - target["separation_m"]),
            "relative_translation_m": float(np.linalg.norm(relative[:3, 3])),
            "relative_rotation_rad": float(Rotation.from_matrix(
                np.asarray(actual["left_from_right"])[:3, :3] @ np.asarray(target["left_from_right"])[:3, :3].T
            ).magnitude()),
        }
    hands = {SIDES[i]: goal.errors(geometry.local[i]) for i, goal in goals.items()}
    curl_error = None
    if len(hands) == 2:
        source_shape = [goal.evidence()["raw_shape"] for goal in goals.values()]
        fitted_shape = [hand["shape"] for hand in hands.values()]
        if all(shape is not None for shape in (*source_shape, *fitted_shape)):
            source_delta = np.asarray(source_shape[1]["curl"]) - source_shape[0]["curl"]
            fitted_delta = np.asarray(fitted_shape[1]["curl"]) - fitted_shape[0]["curl"]
            curl_error = (fitted_delta - source_delta).tolist()
    return {"scoring_tcp": actual, "score_landmarks_palm_local_m": geometry.local.tolist(),
            "score_landmarks_world_m": geometry.landmarks.tolist(), "hand_functional_error": hands,
            "bimanual_right_minus_left_curl_error": curl_error}


def quintic_extrema(displacement, duration_s):
    """Analytic peak derivatives of q(u)=q0+(q1-q0)*(10u^3-15u^4+6u^5)."""
    distance = np.abs(displacement)
    return 1.875 * distance / duration_s, (10. / np.sqrt(3.)) * distance / duration_s ** 2


def bounded_edge(robot, guard, previous, proposal, duration_s):
    """Find a proven edge along the proposed 54-axis direction; include a checked hold."""
    delta = proposal - previous
    speed, _ = quintic_extrema(delta, duration_s)
    speed_ratio = max(1., float(np.max(speed / SPEED_RAD_S)))
    attempts = []
    for fraction in (1., .5, .25, .125, 0.):
        scale = fraction / speed_ratio
        candidate = previous + delta * scale
        low, high = np.minimum(previous, candidate), np.maximum(previous, candidate)
        if not finite_margin(robot, low, high):
            attempts.append({"fraction": scale, "result": "LIMIT_OR_COUPLING"})
            continue
        endpoint = robot.legality(candidate)
        contacts = int(robot.data.ncon)
        if not endpoint["feasible"] or endpoint["collision_clearance_m"] < robot.clearance_m:
            attempts.append({"fraction": scale, "result": "ENDPOINT_DENIED", "endpoint": endpoint})
            continue
        proof = guard.prove(low, high, monotonic_ns() + PROOF_BUDGET_NS)
        attempts.append({"fraction": scale, "result": proof.name, "termination": guard.last_metrics["termination"],
                         "min_sample_gap_m": guard.last_metrics["min_sample_gap_m"]})
        if proof == Reason.PERMIT:
            peak_speed, peak_acceleration = quintic_extrema(candidate - previous, duration_s)
            return candidate, {"attempts": attempts, "endpoint": endpoint, "mujoco_static_ncon": contacts,
                               "peak_abs_qd_rad_s": peak_speed.tolist(), "peak_abs_qdd_rad_s2": peak_acceleration.tolist()}
    return None, {"attempts": attempts}


def hand_goals(row, fit):
    goals, evidence = {}, {}
    for side, valid in enumerate(row["raw_mask"]):
        if not valid:
            continue
        try:
            goal = HandIntent.from_raw(row["raw"][side], fit.basis[side])
        except ValueError as error:
            evidence[SIDES[side]] = {"raw_manus_landmarks_m": row["raw"][side].tolist(), "shape_status": str(error)}
        else:
            goals[side] = goal
            evidence[SIDES[side]] = goal.evidence()
    return goals, evidence


def bridge_record(signed, teleop, named_identity, q):
    if (not named_identity or np.any(q < teleop.bounds[:, 0] - 1e-9)
            or np.any(q > teleop.bounds[:, 1] + 1e-9)):
        return {"status": "UNKNOWN_OUTSIDE_COMMON_NAMED_DOMAIN", "wrist_bridge_mask_by_side": [False, False],
                "hand_bridge_mask_by_side": [False, False]}
    return {"status": "SAME_NAMED_Q_EVALUATED", **bridge_metrics(signed, teleop, q)}


def source_gesture_counts(rows):
    hands = [from_input(row) if row["in_start_window"] else [None, None] for row in rows]
    result = {}
    for gesture in STATIC:
        sides = ("both",) if gesture == "asymmetric_hands" else SIDES
        result[gesture] = {}
        for side in sides:
            mask = [value is not None and value >= 0 for value in (margin(gesture, hand, side) for hand in hands)]
            result[gesture][side] = sum(1 for _ in stable_runs(rows, mask, side))
    result["rapid_repeated_open_close"] = {side: sum(1 for _ in rapid_runs(rows, hands, side)) for side in SIDES}
    # Temporal hand-shape events use the mean non-thumb curl and strictly consecutive eligible observations.
    for name in ("continuous_opening", "continuous_closing", "stop_after_motion", "reversal"):
        result[name] = dict.fromkeys(SIDES, 0)
    for i, side in enumerate(SIDES):
        changes = []
        for j in range(1, len(rows)):
            a, b = hands[j - 1][i], hands[j][i]
            valid = (a is not None and b is not None
                     and abs(rows[j]["tick_ns"] - rows[j - 1]["tick_ns"] - PERIOD_NS) <= CLOCK_TOLERANCE_NS)
            changes.append((np.mean(b["curl"]) - np.mean(a["curl"])) if valid else None)
        marks = {name: [] for name in ("continuous_opening", "continuous_closing", "stop_after_motion", "reversal")}
        for j in range(len(changes)):
            values = changes[max(0, j - 5):j + 1]
            if len(values) < 6 or any(value is None for value in values):
                for labels in marks.values():
                    labels.append(False)
                continue
            past, recent = np.asarray(values[:3]), np.asarray(values[3:])
            closing, opening = bool((recent >= .004).all()), bool((recent <= -.004).all())
            marks["continuous_opening"].append(opening)
            marks["continuous_closing"].append(closing)
            marks["stop_after_motion"].append(bool((np.abs(recent) <= .001).all()
                                                   and ((past >= .004).all() or (past <= -.004).all())))
            marks["reversal"].append((closing and bool((past <= -.004).all()))
                                     or (opening and bool((past >= .004).all())))
        for name, mask in marks.items():
            result[name][side] = sum(enabled and not (j > 0 and mask[j - 1]) for j, enabled in enumerate(mask))
    return {name: {"status": "SOURCE_PROXY_OBSERVED" if any(sides.values()) else "INSUFFICIENT_SOURCE_EVIDENCE",
                   "runs_by_side": sides} for name, sides in result.items()}


def run(args):
    baseline_file = args.baseline / "receipt.json"
    baseline = json.loads(baseline_file.read_bytes())
    geometry = json.loads(args.geometry.read_bytes())
    windows = json.loads(args.window_plan.read_bytes())
    paths = {"baseline": baseline_file, "geometry": args.geometry, "window_plan": args.window_plan,
             "input_ticks": args.input_ticks, "frames": args.frames, "frame_receipt": args.model_receipt,
             "script": Path(__file__), "functional_fit_script": Path(__file__).with_name("functional_hand_intent_candidate.py")}
    raw_events = args.input_ticks.with_name("manus-events.jsonl")
    event_audit = args.input_ticks.with_name("event-audit.json")
    raw_nodes_status = "EXTERNAL_SOURCE_CLOSURE_UNAVAILABLE"
    raw_assets = None
    if raw_events.is_file() and event_audit.is_file():
        paths.update(raw_manus_events=raw_events, event_audit=event_audit)
        audited = json.loads(event_audit.read_bytes())
        raw_assets = audited["manus_assets"]
        raw_nodes_status = "BOUND_FULL_RAW_NODES_BY_SOURCE_INDEX"
    hashes = {name: file_sha(path) for name, path in paths.items()}
    if raw_assets is not None and (audited["root"] != ROOT
                                  or hashes["raw_manus_events"] != audited["artifact_sha256"][raw_events.name]
                                  or hashes["input_ticks"] != audited["artifact_sha256"][args.input_ticks.name]):
        raise ValueError("Raw MANUS event closure differs from its exact source audit")
    if (hashes["geometry"] != GEOMETRY_SHA or hashes["window_plan"] != WINDOW_SHA
            or hashes["frame_receipt"] != EXACT_MODEL_RECEIPT_SHA or hashes["input_ticks"] != windows["input_sha256"]
            or hashes["baseline"] != geometry["sha256"]["original_execution_receipt"]
            or hashes["frames"] != baseline["asset_sha256"]["frames"]
            or any(value["root"] != ROOT for value in (baseline, geometry, windows))
            or any(baseline[name] != geometry[name] for name in ("full", "window"))):
        raise ValueError("Wrong frozen ROOT05 source, archive, calibration, or signed model closure")
    model_identity = json.loads(args.model_receipt.read_bytes())["model_identity"]
    robot = verified_robot(args.model, SIGNED_SHA, model_identity["signed"])
    teleop = verified_robot(args.teleop_model, LIVE_SHA, model_identity["live"]) if args.teleop_model else None
    named_identity = teleop is not None and all(row["same_local_coordinates"] for row in coordinate_table(teleop, robot))
    model_signature = signature(robot, ServoProfile())
    if model_signature != baseline["robot_model_servo"]:
        raise ValueError("Candidate requires the same signed MuJoCo assets, Servo and runtime as the baseline")
    fit = FunctionalFit(robot, SweptEnvelopeV2(robot, max_queries=63, max_depth=12))
    evidence_dir = Path(__file__).resolve().parents[2] / "docs/s0-5/evidence"
    hmb = HMBReader(*(evidence_dir / IDENTITIES[name][0] for name in ("hmb_manifest", "plan", "config")),
                    args.hmb_products, "Train", SIMULATED)
    hand_rows = read_archive(args.baseline, baseline, args.input_ticks, geometry, windows)
    source_rows = list(jsonl(args.input_ticks))
    transform = None
    start_home_path = None
    previous = robot.home.copy()
    previous_tick = previous_end = anchor_versions = None
    reached_start = terminated = False
    home_palm = np.stack([pose(p, r) for p, r in zip(fit.home.palm, fit.home.palm_rotation, strict=True)])
    home_tcp = np.stack([pose(p, r) for p, r in zip(fit.home.wrists, fit.home.rotations, strict=True)])
    proxy_from_tcp = read_frames(args.frames)[3:5] @ np.linalg.solve(home_palm, home_tcp)
    counts = Counter()
    max_speed = np.zeros(54)
    max_acceleration = np.zeros(54)
    score_samples = defaultdict(list)
    args.out.mkdir()
    ledger = args.out / "rows.jsonl.gz"

    with ledger.open("xb") as raw, gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0, compresslevel=3) as stream:
        for hand, source, wrists in zip(hand_rows, source_rows, wrist_rows(args.baseline, baseline, hmb), strict=True):
            key, raw_tracker, registered, source_indices, versions, segment = wrists
            if key != hand["key"] or any(t is not None and t > key[2] for t in source["arrival_ns"]):
                raise ValueError(f"Misaligned or noncausal signed human source at {key}")
            tick = key[2]
            goals, hands = hand_goals(hand, fit)
            raw_proxy = None if registered is None else restored_wrist_pair(registered)
            in_window = hand["window_index"] is not None
            if transform is None and in_window:
                if (hand["window_index"] != 0 or raw_proxy is None or versions is None
                        or not source["nominal_pair_eligible"]):
                    raise ValueError("The frozen START requires a causal registered wrist anchor")
                transform = lock_registered_start(raw_proxy, home_palm, align_yaw=False)
                anchor_versions = versions
            mapped = transform @ raw_proxy if in_window and raw_proxy is not None else None
            target_tcp = mapped @ proxy_from_tcp if mapped is not None else None
            row = {
                "partition": key[0], "partition_tick": key[1], "input_cutoff_ns": tick,
                "start_window_row": hand["window_index"], "legacy_raw_near_pinch_cohort": hand["near_pinch"],
                "signed_masks": {name: source[name] for name in ("joint_valid", "safety_permission", "history_eligible",
                                                                 "nominal_pair_eligible", "pose_valid")},
                "raw_manus_mask": hand["raw_mask"].tolist(), "frozen_target_mask": hand["frozen_mask"].tolist(),
                "frozen_paired_mask": hand["paired"], "source_identity": {name: source[name] for name in (
                    "source_index", "partition_source_index", "writer_identity", "arrival_ns", "receive_ns")},
                "signed_hmb_pose_source_indices": source_indices,
                "signed_hmb_versions": versions, "signed_hmb_segment": segment,
                "HUMAN_FUNCTIONAL_INTENT": {"hands": hands, "tracker_raw_world_transforms": raw_tracker,
                                            "registered_wrist_proxy_transforms": registered,
                                            "registered_wrist_proxy_relative": select_relative(raw_proxy) if raw_proxy is not None else None,
                                            "both_wrist_proxy_mask": registered is not None},
                "FROZEN_ROBOT_MORPHOLOGY": [points.tolist() if valid else None for points, valid in
                                             zip(hand["frozen"], hand["frozen_mask"], strict=True)],
                "ROBOT_MORPHOLOGY_TARGET": None, "ROBOT_FEASIBLE_TARGET": None,
                "kinematic_interval": None, "alternate_teleop_bridge": None, "status": "OUTSIDE_START_WINDOW",
            }
            if in_window and not terminated and versions is not None and versions != anchor_versions:
                terminated = True
                row["status"] = "UNKNOWN_GENERATION_CHANGE"
            elif in_window and not terminated:
                start = tick if previous_end is None else max(tick, previous_end)
                gap = previous_tick is not None and abs(tick - previous_tick - PERIOD_NS) > CLOCK_TOLERANCE_NS
                valid = (source["nominal_pair_eligible"] and target_tcp is not None and len(goals) == 2
                         and not gap and segment >= 0 and versions is not None)
                candidate = previous.copy()
                row["status"] = "HOLD_CLOCK_GAP" if gap else "HOLD_SOURCE_INVALID"
                if valid:
                    wrist_target = SimpleNamespace(wrist=target_tcp[:, :3, 3], rotation=target_tcp[:, :3, :3])
                    candidate = oracle.wrist_seed(robot, wrist_target, previous)
                    fit_status = {}
                    for side in range(2):
                        hand_q, fit_status[SIDES[side]] = fit.solve(goals, [side], previous,
                                                                   max_evaluations=MAX_HAND_FIT_EVALUATIONS)
                        block = slice(14 + side * 20, 34 + side * 20)
                        candidate[block] = hand_q[block]
                    row["ROBOT_MORPHOLOGY_TARGET"] = {"q_candidate_rad": candidate.tolist(),
                                                       "mapped_wrist_proxy": select_relative(mapped),
                                                       "desired_scoring_tcp": select_relative(target_tcp),
                                                       "fit": fit_status,
                                                       **fk_evidence(robot.geometry(candidate), goals, target_tcp)}
                    if hand["window_index"] == 0:
                        anchor_error = row["ROBOT_MORPHOLOGY_TARGET"]["scoring_tcp"]["tracking_error"]
                        within_anchor_tolerances = (max(anchor_error["position_m"]) <= ARM_START_POSITION_M
                                                    and max(anchor_error["rotation_rad"]) <= ARM_START_ROTATION_RAD)
                        anchor_proof = certify(robot, fit.guard, candidate)
                        if "feasible" in anchor_proof.get("endpoint", {}):
                            anchor_proof["endpoint"]["feasible"] = bool(anchor_proof["endpoint"]["feasible"])
                        start_home_path = {"source_cutoff_ns": tick, "wrist_target_error": anchor_error,
                                           "wrist_target_tolerances_met": within_anchor_tolerances,
                                           "proof": anchor_proof}
                accepted, proof = bounded_edge(robot, fit.guard, previous, candidate, PERIOD_NS / 1e9)
                row["kinematic_interval"] = {"start_ns": start, "end_ns": start + PERIOD_NS,
                                              "start_q_rad": previous.tolist(), **proof}
                if accepted is None:
                    terminated = True
                    row["status"] = "UNKNOWN_HOLD_UNPROVEN"
                else:
                    previous_end = start + PERIOD_NS
                    previous_tick = tick
                    row["kinematic_interval"]["end_q_rad"] = accepted.tolist()
                    max_speed = np.maximum(max_speed, proof["peak_abs_qd_rad_s"])
                    max_acceleration = np.maximum(max_acceleration, proof["peak_abs_qdd_rad_s2"])
                    if valid:
                        evidence = fk_evidence(robot.geometry(accepted), goals, target_tcp)
                        error = evidence["scoring_tcp"]["tracking_error"]
                        at_start = max(error["position_m"]) <= ARM_START_POSITION_M and max(error["rotation_rad"]) <= ARM_START_ROTATION_RAD
                        exact = bool(np.array_equal(accepted, candidate))
                        moved = bool(np.max(abs(accepted - previous)) > 1e-9)
                        row["status"] = "TRACKING_CANDIDATE" if reached_start else "APPROACHING_WRIST_PROXY"
                        if not reached_start and at_start:
                            row["status"] = "CURRENT_WRIST_PROXY_ALIGNMENT"
                            reached_start = True
                        elif not moved and not exact:
                            row["status"] = "HOLD_CANDIDATE_UNPROVEN"
                        feasibility = ("EXACT_MORPHOLOGY_CANDIDATE" if exact else
                                       "PROVEN_APPROXIMATION" if moved else "CERTIFIED_HOLD_ONLY")
                        row["ROBOT_FEASIBLE_TARGET"] = {"q_rad": accepted.tolist(), "status": feasibility,
                                                        "dynamic_tracking_qualified": False, **evidence}
                        for name, value in error.items():
                            score_samples[name].append(value)
                        if hand["near_pinch"]:
                            right = evidence["hand_functional_error"]["right"]
                            score_samples["legacy_right_thumb_index_aperture_m"].append(right["tip_pair_aperture_m"][0])
                            score_samples["legacy_right_thumb_index_vector_error_m"].append(right["tip_pair_vector_error_m"][0])
                    if teleop is not None:
                        row["alternate_teleop_bridge"] = bridge_record(robot, teleop, named_identity, accepted)
                        for mask in ("wrist_bridge_mask_by_side", "hand_bridge_mask_by_side"):
                            for side, passed in zip(SIDES, row["alternate_teleop_bridge"][mask], strict=True):
                                counts[f"TELEOP_{mask}_{side}_{'PASS' if passed else 'MASKED'}"] += 1
                    previous = accepted
            elif in_window:
                row["status"] = "TERMINATED_WITHOUT_QUALIFIED_RESUME"
            counts[row["status"]] += 1
            if row["ROBOT_MORPHOLOGY_TARGET"] is not None:
                counts["MORPHOLOGY_TARGET_ROWS"] += 1
            if row["ROBOT_FEASIBLE_TARGET"] is not None:
                counts[row["ROBOT_FEASIBLE_TARGET"]["status"]] += 1
            stream.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())

    write_json(args.out / "summary.json", {
        "schema": SCHEMA, "scope": "ROOT05_KINEMATIC_DIAGNOSTIC_ONLY", "root": ROOT,
        "formal_coverage_credit": False, "hardware_authorization": False, "physics_substeps": 0,
        "wrist_convention": "WRIST_PROXY_ONLY", "historical_anatomical_attachment": "UNKNOWN",
        "signed_model_servo": model_signature, "signed_model_sha256": SIGNED_SHA, "joint_order": robot.names,
        "alternate_model_sha256": LIVE_SHA if teleop is not None else None, "signed_home_q_rad": robot.home.tolist(),
        "fixed_world_from_recording": transform.tolist(), "proxy_from_scoring_tcp": proxy_from_tcp.tolist(),
        "full": baseline["full"], "window": baseline["window"], "rows": len(hand_rows), "counts": counts,
        "clock": "Each interval starts at or after its signed input cutoff, and after the prior certified interval.",
        "path": "Causal quintic rest-to-rest edges with continuous position, velocity and acceleration at knots."
                " Initial configuration is signed Home. Every accepted edge has an independent all-pairs swept certificate.",
        "path_interpolation": [0, 0, 0, 10, -15, 6], "path_duration_ns": PERIOD_NS,
        "nonadjacent_clock": "The last certified zero-velocity state is held through recorded clock gaps.",
        "speed_limit_rad_s": SPEED_RAD_S.tolist(), "peak_abs_velocity_rad_s": max_speed.tolist(),
        "peak_abs_acceleration_rad_s2": max_acceleration.tolist(), "acceleration_limit_status": "UNSPECIFIED_REPORTED_ONLY",
        "hold_contact_scope": "Signed collision geometry at unchanged clearance. Static MuJoCo contacts are counted separately."
                              " No external pad measurements or approved contact exceptions were available.",
        "start_tolerance": {"position_m": ARM_START_POSITION_M, "rotation_rad": ARM_START_ROTATION_RAD},
        "first_anchor_home_path": start_home_path, "current_wrist_proxy_alignment_observed": reached_start,
        "terminated_on_unproven_hold": terminated,
        "source_gesture_proxies": source_gesture_counts(source_rows),
        "raw_manus_nodes": {"status": raw_nodes_status, "source_mcap_assets": raw_assets,
                            "record_key": "source_identity.source_index"},
        "source_temporal_proxy_rules": "Consecutive three-tick curl changes of magnitude at least 0.004 mark opening/closing."
                                       " A three-tick change magnitude at most 0.001 immediately afterward marks a stop."
                                       " Three consecutive opposite-sign changes immediately afterward mark a reversal.",
        "error_quantiles_p50_p95_max": {name: np.quantile(value, [.50, .95, 1.], axis=0).tolist()
                                        for name, value in score_samples.items()},
        "sha256": {**hashes, "ledger": file_sha(ledger)},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline", "geometry", "window-plan", "input-ticks", "frames", "model", "model-receipt",
                 "hmb-products", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--teleop-model", type=Path)
    run(parser.parse_args())
