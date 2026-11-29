#!/usr/bin/env python3
"""Verify post-SDK candidate custody and compare paired sampled playback."""

import argparse
from collections import Counter
import itertools
from pathlib import Path

import numpy as np

from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha, write_json
from dexgym.tasks.direct.wholebody_s05.v1.task import SUBSTEPS
from reprocess_sdk_hand_zero import LANES, ROOT5, load_json, statistics, verified_manifest
from screen_causal_rmb_physics import read_arrays
from sdk_hand_zero_projection import HARD_MAX_JOINT_DELTA_DEG


REF_FIELDS = (
    "tick_ns", "root_tick_index", "five_frame_candidate", "q_nominal", "q_nominal_mask",
    "q_nominal_original", "nominal_valid", "source_nominal_valid", "projection_status",
    "before_gap_mm", "after_gap_mm", "after_gap_mm_mask", "max_tip_shift_mm",
)
PHYSICS_FIELDS = (
    "tick_ns", "reason", "substep_observed", "physical_substeps", "physical_valid", "history_valid",
    "penetration_substep_m", "clearance_substep_m", "reset_boundary",
)


def sample_checks(source, entry, reference, values):
    check = read_arrays(source.parent, entry, PHYSICS_FIELDS)
    np.testing.assert_array_equal(check["tick_ns"], reference["tick_ns"])
    observed = check["substep_observed"].sum(axis=1)
    if np.any(observed > check["physical_substeps"]):
        raise ValueError("More observations were archived than were integrated")
    complete = check["physical_valid"]
    if np.any(check["physical_substeps"][complete] != SUBSTEPS) or np.any(observed[complete] != SUBSTEPS):
        raise ValueError("A partial integration was counted as a complete interval")
    observed_depth = check["penetration_substep_m"][check["substep_observed"]]
    if np.any(check["penetration_substep_m"][complete] > 0) or np.any(check["clearance_substep_m"][complete] < 0):
        raise ValueError("A completed sampled interval contains geometric penetration")
    values["completed"] += int(complete.sum())
    values["history_on_original"] += int(np.count_nonzero(check["history_valid"] & reference["five_frame_candidate"]))
    values["reset_boundaries"] += int(check["reset_boundary"].sum())
    values["integrated_substeps"] += int(check["physical_substeps"].sum())
    values["observed_substeps"] += int(observed_depth.size)
    values["penetrating_substeps"] += int(np.count_nonzero(observed_depth > 0))
    return check, observed_depth[observed_depth > 0] * 1000


def verify_root(root):
    paths, manifests = {}, {}
    for name in ("reference", "physical", "parent_reference", "parent_physical", "raw_zero_physical"):
        paths[name], manifests[name] = verified_manifest(root["manifests"][name])
    corrected, raw = manifests["physical"], manifests["raw_zero_physical"]
    if any(mode["sampled_clearance_min_m"] != 0 for mode in (corrected, raw)):
        raise ValueError("Projection parity comparison changed the static/sampled cutoff")
    if corrected["servo_signature"]["sha256"] != raw["servo_signature"]["sha256"]:
        raise ValueError("Projection parity comparison changed the Servo")
    if corrected["command_max_step_rad"] != raw["command_max_step_rad"]:
        raise ValueError("Projection parity comparison changed the command-step limits")
    if corrected["candidate_manifest_sha256"] != file_sha(paths["reference"]):
        raise ValueError("Projected replay does not identify the candidate")
    if raw["candidate_manifest_sha256"] != file_sha(paths["parent_reference"]):
        raise ValueError("Raw replay does not identify the source reference")
    stats = {mode: Counter() for mode in ("physical", "raw_zero_physical", "parent_physical", "static", "paired")}
    depths, joint_moves, fingertip_moves = [], [], []
    tick = 0
    entries = [manifests[k]["partitions"] for k in paths]
    for ref_entry, new_entry, source_entry, original_entry, raw_entry in zip(*entries, strict=True):
        if len({e["source_manifest_sha256"] for e in (ref_entry, new_entry, source_entry, original_entry, raw_entry)}) != 1:
            raise ValueError("Reference or replay changed partition provenance")
        candidate = read_arrays(paths["reference"].parent, ref_entry, REF_FIELDS)
        source = read_arrays(paths["parent_reference"].parent, source_entry,
                             ("tick_ns", "q_nominal", "nominal_valid", "five_frame_candidate"))
        np.testing.assert_array_equal(candidate["tick_ns"], source["tick_ns"])
        np.testing.assert_array_equal(candidate["root_tick_index"], np.arange(tick, tick + ref_entry["rows"]))
        tick += ref_entry["rows"]
        np.testing.assert_array_equal(candidate["q_nominal_original"], source["q_nominal"])
        np.testing.assert_array_equal(candidate["source_nominal_valid"], source["nominal_valid"])
        np.testing.assert_array_equal(candidate["five_frame_candidate"], source["five_frame_candidate"])
        q, old = candidate["q_nominal"], candidate["q_nominal_original"]
        valid = candidate["nominal_valid"]
        np.testing.assert_array_equal(valid, candidate["q_nominal_mask"].all(axis=1))
        np.testing.assert_array_equal(q[valid, :14], old[valid, :14])
        lanes = candidate["projection_status"]
        np.testing.assert_array_equal(valid, (lanes == LANES["UNCHANGED"]) | (lanes == LANES["REPAIRED"]))
        unchanged, repaired = lanes == LANES["UNCHANGED"], lanes == LANES["REPAIRED"]
        np.testing.assert_array_equal(q[unchanged], old[unchanged])
        if np.any(candidate["before_gap_mm"][repaired] >= 0):
            raise ValueError("Projection changed a pose outside the input penetration domain")
        if not candidate["after_gap_mm_mask"][valid].all() or np.any(candidate["after_gap_mm"][valid] < 0):
            raise ValueError("Negative or unknown signed gap accepted in candidate")
        delta = np.rad2deg(np.max(np.abs(q[repaired].astype(np.float64) - old[repaired]), axis=1))
        if np.any(delta > HARD_MAX_JOINT_DELTA_DEG):
            raise ValueError("Correction exceeds the per-axis bound")
        joint_moves.extend(delta.tolist())
        fingertip_moves.extend(candidate["max_tip_shift_mm"][repaired].tolist())
        stats["static"].update({k: int(np.count_nonzero(lanes == v)) for k, v in LANES.items()})
        labels = ("physical", "raw_zero_physical", "parent_physical")
        paired = {}
        for label, table in zip(labels, (new_entry, raw_entry, original_entry), strict=True):
            values, penetration = sample_checks(paths[label], table, candidate, stats[label])
            paired[label] = values["physical_valid"]
            if label == "physical":
                depths.extend(penetration.tolist())
        base, new = paired["raw_zero_physical"], paired["physical"]
        stats["paired"].update({"both_complete": int((base & new).sum()), "only_raw": int((base & ~new).sum()),
                                "only_projected": int((~base & new).sum()), "neither_complete": int((~base & ~new).sum())})
    if tick != root["planned_ticks"]:
        raise ValueError("Audit lost original rows")
    for mode in ("physical", "raw_zero_physical", "parent_physical"):
        if stats[mode]["completed"] != manifests[mode]["reason_counts"].get("COMPLETE", 0):
            raise ValueError("Physical count differs from the archived manifest")
        if stats[mode]["integrated_substeps"] != manifests[mode]["physical_counts"].get("physics_substeps", 0):
            raise ValueError("Physical substep ledger differs from the archived manifest")
    return stats, depths, joint_moves, fingertip_moves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cohort = load_json(args.cohort)
    roots = list(itertools.chain.from_iterable(split["roots"] for split in cohort["splits"].values()))
    if not roots or any(root["status"] != "REPLAYED_DIAGNOSTIC_CANDIDATE" for root in roots):
        raise ValueError("A paired cohort is not complete")
    all_depths, moves, shifts = [], [], []
    all_counts, root_records = {}, {}
    for root in roots:
        counts, depth, joints, fingertips = verify_root(root)
        totals = all_counts.setdefault(root["split"], {name: Counter() for name in counts})
        for name, rows in counts.items():
            totals[name].update(rows)
        if root["root"] == ROOT5:
            root_records["root5"] = {"counts": counts, "penetration_depth_mm": statistics(depth)}
        all_depths.extend(depth)
        moves.extend(joints)
        shifts.extend(fingertips)
        print("checked", root["root"], root["planned_ticks"], flush=True)
    write_json(args.out, {
        "scope": "DIAGNOSTIC_ONLY", "cohort_sha256": file_sha(args.cohort),
        "root_count": len(roots), "planned_ticks": sum(root["planned_ticks"] for root in roots),
        "counts": all_counts, "selected_root_records": root_records,
        "corrected_max_joint_change_deg": statistics(moves),
        "corrected_max_tip_shift_mm": statistics(shifts),
        "projected_physical_penetration_depth_mm": statistics(all_depths),
    })


if __name__ == "__main__":
    main()
