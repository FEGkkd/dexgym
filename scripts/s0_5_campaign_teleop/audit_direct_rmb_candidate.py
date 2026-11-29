#!/usr/bin/env python3
"""Audit physical coverage and direct geometry on a fixed candidate cohort."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from dexgym.tasks.direct.wholebody_s05.v1.rmb import human_motion_features as feature
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha, write_json
from screen_causal_rmb_physics import read_arrays


SCORE_FIELDS = {
    "wrist_xyz": "mm", "wrist_rotation": "deg", "world_tip_xyz": "mm", "relative_wrist_xyz": "mm",
    "relative_wrist_rotation": "deg", "wrist_separation": "mm",
    "finger_direction": "deg", "joint_bend": "deg", "local_landmark_normalized_xyz": "dimensionless",
    "tip_pair_xyz": "mm", "pinch_xyz": "mm", "aperture": "dimensionless",
    "cross_normalized_xyz": "dimensionless",
}
PHYSICS = ("physical_valid", "physical_segment", "history_valid", "q_actual", "q_issued",
           "actual_wrist_xyz", "actual_wrist_rotation",
           "actual_palm_xyz", "actual_palm_rotation", "actual_local_landmarks_xyz", "actual_world_landmarks_xyz")
SIDES = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "little")


def dist(name, a, b):
    if name.endswith("rotation"):
        return np.rad2deg(feature.so3_distance(a, b))
    if name == "finger_direction":
        return np.rad2deg(np.arccos(np.clip((a*b).sum(axis=-1), -1., 1.)))
    if name == "joint_bend":
        return np.rad2deg(np.abs(a-b))
    if name in ("wrist_separation", "aperture"):
        return np.abs(a-b) * (1000 if name == "wrist_separation" else 1)
    if name == "local_landmark_normalized_xyz":
        return np.linalg.norm(a[..., -1, :] - b[..., -1, :], axis=-1)
    return np.linalg.norm(a-b, axis=-1) * (1000 if SCORE_FIELDS[name] == "mm" else 1)


def describe(values):
    if not values.size:
        return {"count": 0}
    return {"count": int(values.size),
            **dict(zip(("p50", "p95", "p99", "max"), np.quantile(values, [.5, .95, .99, 1.]).tolist(), strict=True))}


def score(source, actual, pairs, domain, collection):
    for field, unit in SCORE_FIELDS.items():
        target = source[f"human_{field}"]
        valid = source[f"human_{field}_mask"] & actual[f"{field}_mask"]
        if field == "local_landmark_normalized_xyz":
            valid = valid[..., -1]
        valid &= domain.reshape((-1,) + (1,) * (valid.ndim-1))
        errors = dist(field, target, actual[field])
        collection.setdefault((pairs, field, "all", unit), []).append(errors[valid])
        if field == "world_tip_xyz":
            complete = valid.all(axis=(1, 2))
            collection.setdefault((pairs, field, "per_frame_max_ten", unit), []).append(errors[complete].max(axis=(1, 2)))
        if field in ("relative_wrist_xyz", "relative_wrist_rotation", "wrist_separation", "cross_normalized_xyz"):
            continue
        for side, name in enumerate(SIDES):
            collection.setdefault((pairs, field, name, unit), []).append(errors[:, side][valid[:, side]])
            if field in ("finger_direction", "joint_bend", "local_landmark_normalized_xyz", "world_tip_xyz"):
                for digit, finger in enumerate(FINGERS):
                    collection.setdefault((pairs, field, f"{name}/{finger}", unit), []).append(
                        errors[:, side, digit][valid[:, side, digit]])


def root_audit(reference, physical):
    ref, sim = [json.loads(path.read_bytes()) for path in (reference, physical)]
    if sim["candidate_manifest_sha256"] != file_sha(reference) or ref["root"] != sim["root"]:
        raise ValueError("Physical evidence does not identify the reference")
    source_keys = ["tick_ns", "nominal_valid", "five_frame_candidate", "human_wrist_xyz_mask",
                   "human_wrist_rotation_mask", "human_world_tip_xyz_mask",
                   "human_registered_wrist_xyz", "human_registered_wrist_xyz_mask", "human_wrist_separation",
                   "human_wrist_separation_mask", "human_manus_node_xyz_mask"]
    for prefix in ("human", "nominal"):
        for name in SCORE_FIELDS:
            source_keys += [f"{prefix}_{name}", f"{prefix}_{name}_mask"]
    calibration = ref["calibration"]
    samples = {}
    counts = Counter()
    start_distance_error = []
    all_actions = Counter()
    history_streak = 0
    previous_frame = None
    for left, right in zip(ref["partitions"], sim["partitions"], strict=True):
        if left["key"] != right["key"]:
            raise ValueError("Reference and physical lineage differ")
        bank = read_arrays(reference.parent, left, set(source_keys))
        actual = read_arrays(physical.parent, right, ("tick_ns", *PHYSICS))
        if not np.array_equal(bank["tick_ns"], actual["tick_ns"]):
            raise ValueError("Reference and physical clocks differ")
        nominal = {k.removeprefix("nominal_"): bank[k] for k in bank if k.startswith("nominal_") and k != "nominal_valid"}
        include = actual["physical_valid"]
        q = actual["q_actual"]
        q_error = np.abs(q - actual["q_issued"])
        samples.setdefault(("execution", "joint_position", "all", "rad"), []).append(q_error[include].ravel())
        p, r = feature.robot_proxy_wrist(actual["actual_palm_xyz"], actual["actual_palm_rotation"],
                                         calibration["proxy_from_model_palm"])
        xyz = actual["actual_world_landmarks_xyz"][..., -1, :]
        measured = feature.robot_motion_features(
            p, r, actual["actual_local_landmarks_xyz"], xyz, model_palm_from_hand=calibration["model_palm_from_hand"],
            hand_scale_m=calibration["hand_scale_m"], pair_scale_m=calibration["pair_scale_m"],
        )
        valid_geometry = include & bank["human_wrist_xyz_mask"].all(axis=1) & bank["human_wrist_rotation_mask"].all(axis=1)
        valid_geometry &= bank["human_world_tip_xyz_mask"].all(axis=(1,2))
        valid_causal_history = np.zeros(len(include), dtype=bool)
        for i, (tick, segment, valid) in enumerate(zip(actual["tick_ns"], actual["physical_segment"], valid_geometry, strict=True)):
            if not valid or previous_frame != (tick-20_000_000, segment):
                history_streak = 0
            history_streak += bool(valid)
            previous_frame = (tick, segment)
            valid_causal_history[i] = history_streak >= 5
        counts.update(sampled_complete=int(include.sum()), sampled_with_full_targets=int(valid_geometry.sum()),
                      sampled_history=int(actual["history_valid"].sum()),
                      sampled_history_intersection_original=int((actual["history_valid"] & bank["five_frame_candidate"]).sum()),
                      sampled_five_full_target_ticks=int(valid_causal_history.sum()),
                      sampled_five_full_target_original_intersection=int((valid_causal_history & bank["five_frame_candidate"]).sum()))
        score(bank, nominal, "nominal_to_human", bank["nominal_valid"], samples)
        score(bank, nominal, "matched_nominal_to_human", include, samples)
        score(bank, measured, "measured_to_same_held_human", include, samples)
        score({f"human_{k}": v for k, v in nominal.items()}, measured, "measured_to_issued_nominal", include, samples)
        good = bank["human_wrist_separation_mask"] & bank["human_registered_wrist_xyz_mask"].all(axis=1)
        original_gap = np.linalg.norm(np.diff(bank["human_registered_wrist_xyz"], axis=1)[:, 0], axis=-1)
        start_distance_error.append(np.abs(original_gap[good] - bank["human_wrist_separation"][good]))
        pinch = np.linalg.norm(bank["human_pinch_xyz"],axis=-1)
        aperture = bank["human_aperture"]
        for side, name in enumerate(SIDES):
            for j, finger in enumerate(FINGERS[1:]):
                all_actions[f"{name}_thumb_{finger}_within_20mm"] += int(
                    (bank["human_pinch_xyz_mask"][:, side,j] & (pinch[:,side,j] <= .020)).sum())
            bend = bank["human_joint_bend"][:,side,1:].mean(axis=(1,2))
            valid = bank["human_joint_bend_mask"][:,side,1:].all(axis=(1,2))
            all_actions[f"{name}_low_bend_proxy"] += int((valid & (bend < .30)).sum())
            all_actions[f"{name}_high_bend_proxy"] += int((valid & (bend > .85)).sum())
            all_actions[f"{name}_wide_aperture_proxy"] += int(
                (bank["human_aperture_mask"][:,side].all(axis=1) & (aperture[:,side].mean(axis=1) > .5)).sum())
    return {
        "scope": "DIAGNOSTIC_ONLY", "root": ref["root"],
        "reference_manifest_sha256": file_sha(reference), "physical_manifest_sha256": file_sha(physical),
        "denominators": ref["denominators"], "candidate_counts": ref["row_counts"], "physical_counts": sim["physical_counts"],
        "reasons": sim["reason_counts"], "feature_qualified_sampled_counts": counts,
        "unscaled_pair_distance_discrepancy_m": describe(np.concatenate(start_distance_error)),
        "feature_shape_proxies": all_actions,
        "score": [{"comparison": pairs, "feature": field, "scope": group, "unit": unit,
                   **describe(np.concatenate(values))} for (pairs, field, group, unit), values in sorted(samples.items())],
        "time_semantics": "Physical geometry sampled after 10 substeps, compared with target held for that interval",
    }


def cohort_audit(cohort, train_stage, validation_stage):
    expected = {r["root"]: r for r in cohort["selected_roots"]}
    rows = [r for stage in (train_stage, validation_stage) for r in stage["rows"]]
    if {r["root"] for r in rows} != expected.keys() or len(rows) != 32:
        raise ValueError("Exactly 32 signed root attempts are required")
    if train_stage["frozen_input_sha256"] != validation_stage["frozen_input_sha256"]:
        raise ValueError("Validation candidate differs from the Train freeze")
    result = {}
    solver_identities, servo_identities = set(), set()
    source_inputs = {split: {asset["sha256"] for row in expected.values() if row["split"] == split
                             for asset in row["inputs"]} for split in ("Train", "Validation")}
    if source_inputs["Train"] & source_inputs["Validation"]:
        raise ValueError("Train and Validation share a raw input asset")
    for split in ("Train", "Validation"):
        items = [r for r in rows if r["split"] == split]
        totals = Counter(roots=len(items), planned_ticks=sum(r["planned_ticks"] for r in items),
                         partitions=sum(r["partition_count"] for r in items))
        failure = Counter()
        for r in items:
            if r["planned_ticks"] != expected[r["root"]]["planned_ticks"]:
                raise ValueError("Root planned denominator changed")
            totals[r["status"]] += 1
            ref = r["manifests"].get("reference")
            sim = r["manifests"].get("physical")
            if ref:
                totals.update(ref["counts"])
                totals["joint_valid_for_built_roots"] += ref["denominators"]["joint_valid_ticks"]
                totals["five_frame_for_built_roots"] += ref["denominators"]["five_frame_ticks"]
            if sim:
                totals.update(sim["counts"])
                failure.update(sim["reasons"])
                audit = split_entry_counts(ref, sim, solver_identities, servo_identities)
                totals.update(audit)
        result[split] = {"counts": totals, "reason_counts": failure, "roots": items}
    if len(solver_identities) > 1 or len(servo_identities) > 1:
        raise ValueError("A screened root changed its geometry generator or signed Servo")
    return {"schema": "s05.direct_geometry_cohort_candidate.v1", "scope": "DIAGNOSTIC_ONLY",
            "formal_training_qualified": False, "formal_coverage_credit": False,
            "original_hmb_totals": {"roots": 32, "partitions": 308, "planned_ticks": 116613,
                                    "joint_valid_ticks": 114532, "five_frame_candidates": 110796},
            "raw_cross_split_asset_overlap": 0, "frozen_input_sha256": train_stage["frozen_input_sha256"], "splits": result}


def split_entry_counts(ref, sim, solver_ids, servo_ids):
    ref_path, sim_path = Path(ref["path"]), Path(sim["path"])
    if file_sha(ref_path) != ref["sha256"] or file_sha(sim_path) != sim["sha256"]:
        raise ValueError("Per-root manifest SHA changed after construction")
    rb, pb = (json.loads(path.read_bytes()) for path in (ref_path, sim_path))
    if pb["candidate_manifest_sha256"] != ref["sha256"] or rb["root"] != pb["root"]:
        raise ValueError("Per-root candidate identity differs from its physical sidecar")
    solver_ids.add(json.dumps(rb["identity"]["implementations_sha256"], sort_keys=True))
    servo_ids.add(pb["servo_signature"]["sha256"])
    fields = ("tick_ns", "five_frame_candidate", "human_wrist_xyz_mask",
              "human_wrist_rotation_mask", "human_world_tip_xyz_mask")
    counts = Counter()
    previous, streak = None, 0
    for a, b in zip(rb["partitions"], pb["partitions"], strict=True):
        x = read_arrays(ref_path.parent, a, fields)
        y = read_arrays(sim_path.parent, b, ("tick_ns", "physical_valid", "physical_segment", "history_valid"))
        if a["key"] != b["key"] or not np.array_equal(x["tick_ns"], y["tick_ns"]):
            raise ValueError("Candidate and recorded physical rows differ")
        valid = (y["physical_valid"] & x["human_wrist_xyz_mask"].all(axis=1)
                 & x["human_wrist_rotation_mask"].all(axis=1) & x["human_world_tip_xyz_mask"].all(axis=(1,2)))
        counts["sampled_full_direct_targets"] += int(valid.sum())
        counts["sampled_history_original_intersection"] += int((y["history_valid"] & x["five_frame_candidate"]).sum())
        for tick, segment, good, original in zip(y["tick_ns"], y["physical_segment"], valid,
                                                x["five_frame_candidate"], strict=True):
            if not good or previous != (tick-20_000_000, segment):
                streak = 0
            streak += bool(good)
            previous = (tick, segment)
            counts["sampled_full_target_histories"] += streak >= 5
            counts["sampled_full_target_original_intersection"] += int(streak >= 5 and original)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "physical", "cohort", "train", "validation", "out"):
        parser.add_argument(f"--{name}", type=Path, required=name == "out")
    args = parser.parse_args()
    if args.reference and args.physical and not any((args.cohort, args.train, args.validation)):
        result = root_audit(args.reference, args.physical)
    elif args.cohort and args.train and args.validation and not any((args.reference, args.physical)):
        result = cohort_audit(*(json.loads(path.read_bytes()) for path in (args.cohort, args.train, args.validation)))
    else:
        parser.error("Use one reference/physical pair or the cohort and both split stage receipts")
    write_json(args.out, result)


if __name__ == "__main__":
    main()
