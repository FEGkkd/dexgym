#!/usr/bin/env python3
"""Replay the signed post-Wuji candidate with a 1 mm dynamic-only diagnostic cutoff."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
from time import perf_counter
import traceback

import mujoco
import numpy as np
import torch

from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha, write_json
from dexgym.tasks.direct.wholebody_s05.v1.task.physics import signature
from reprocess_sdk_hand_zero import (
    PARTITION_METADATA, indexed, load_json, physical_manifest, statistics, verified_manifest, write_tables,
)
from screen_causal_rmb_physics import FIELDS, MAX_STEP_RAD, Reason, SampledCandidateServo, Screen, read_arrays
from swept_live_guard import SIGNED_SHA, verified_robot


DYNAMIC_LIMIT_M = .001
SCHEMA = "s05.post_sdk_dynamic_submillimeter_replay.v1"


class SubmillimeterServo(SampledCandidateServo):
    """Independent geometry arbitrates only discrepant contacts in sampled simulation."""

    def _contact_valid(self, data, depth):
        suspicious = set()
        for contact in data.contact:
            if not np.isfinite(contact.dist):
                return False
            if contact.dist <= -DYNAMIC_LIMIT_M:
                suspicious.add(tuple(sorted(map(int, contact.geom))))
        if not np.isfinite(depth) or (depth >= DYNAMIC_LIMIT_M and not suspicious):
            return False
        for a, b in suspicious:
            gap = mujoco.mj_geomDistance(self.model, data, a, b, .005, None)
            if not self._gap_valid(gap):
                return False
        return True

    def _gap_valid(self, gap):
        return np.isfinite(gap) and min(gap, float(np.float32(gap))) > -DYNAMIC_LIMIT_M


class SubmillimeterScreen(Screen):
    servo_class = SubmillimeterServo


def compare_prior(screen, source_path, entry, previous):
    """Classify archived zero-gap stops before the dynamics are rerun."""
    rows = previous["reason"] == Reason.ACTUAL_CONTACT
    selected = previous["substep_observed"] & rows[:, None] & (previous["penetration_substep_m"] > 0)
    if np.count_nonzero(rows) != np.count_nonzero(selected):
        raise ValueError("Expected the original replay to stop on its first penetrating substep")
    raw = previous["penetration_substep_m"]
    gap = previous["clearance_substep_m"]
    shallow = selected & (raw < DYNAMIC_LIMIT_M) & (gap > -DYNAMIC_LIMIT_M)
    discrepant = selected & (raw >= DYNAMIC_LIMIT_M) & (gap > -DYNAMIC_LIMIT_M)
    confirmed = 0
    exceptions = []
    if np.any(discrepant):
        q = read_arrays(source_path.parent, entry, ("q_substep",))["q_substep"]
        for tick, substep in zip(*np.nonzero(discrepant), strict=True):
            screen.robot.set(q[tick, substep], contacts=True)
            data = screen.robot.data
            exact_gap = screen.guard.sweep.pose_gap(q[tick, substep])
            accepted = screen.servo._gap_valid(exact_gap) and (
                screen.servo._contact_valid(data, float(raw[tick, substep])))
            confirmed += int(accepted)
            exceptions.append({
                "tick_ns": int(previous["tick_ns"][tick]), "substep": int(substep) + 1,
                "old_contact_depth_mm": float(raw[tick, substep]) * 1000,
                "requeried_signed_gap_mm": float(exact_gap) * 1000, "allowed_at_1mm": bool(accepted),
            })
    return Counter({
        "prior_penetration_stops": int(np.count_nonzero(rows)),
        "prior_shallow_samples": int(np.count_nonzero(shallow)),
        "prior_discrepancies_rechecked": int(np.count_nonzero(discrepant)),
        "prior_discrepancies_allowed": confirmed,
        "prior_penetration_samples_allowed": int(np.count_nonzero(shallow)) + confirmed,
    }), exceptions


def process(root, args):
    torch.set_num_threads(1)
    started = perf_counter()
    files = root["manifests"]
    reference_path, reference = verified_manifest(files["reference"])
    baseline_path, baseline = verified_manifest(files["physical"])
    if not (reference["root"] == baseline["root"] == root["root"]
            and reference["split"] == baseline["split"] == root["split"]
            and reference["planned_ticks"] == baseline["planned_ticks"] == root["planned_ticks"]):
        raise ValueError("Reference and previous replay do not identify the same source")
    if (baseline["candidate_manifest_sha256"] != file_sha(reference_path)
            or baseline["sampled_clearance_min_m"] != 0 or reference["candidate_clearance_mm"] != 0
            or reference["formal_coverage_credit"] or baseline["formal_coverage_credit"]):
        raise ValueError("Expected a frozen diagnostic post-Wuji reference and zero-gap replay")
    identity = load_json(args["model_receipt"])["model_identity"]["signed"]
    robot = verified_robot(args["model"], SIGNED_SHA, identity)
    screen = SubmillimeterScreen(robot, sampled_clearance_m=0.)
    if (reference["joint_names"] != list(robot.names) or reference["signed_model_sha256"] != SIGNED_SHA
            or baseline["servo_signature"]["sha256"] != signature(robot, screen.profile)["sha256"]
            or baseline["command_max_step_rad"] != MAX_STEP_RAD.tolist()):
        raise ValueError("Model, Servo or command constraints changed across the paired replay")
    out = args["out"] / "attempts" / root["root"].removeprefix("capture:") / "physical"
    out.mkdir(parents=True, exist_ok=False)
    audited, prior_cross, substeps = Counter(), Counter(), Counter()
    partitions, exceptions, depths = [], [], []
    for entry, earlier in zip(reference["partitions"], baseline["partitions"], strict=True):
        if any(entry[key] != earlier[key] for key in PARTITION_METADATA):
            raise ValueError("Projected and old physical partitions have different origin")
        values = read_arrays(reference_path.parent, entry, (*FIELDS, "source_nominal_valid", "five_frame_candidate"))
        previous = read_arrays(baseline_path.parent, earlier, (
            "tick_ns", "reason", "physical_valid", "penetration_substep_m", "clearance_substep_m", "substep_observed"))
        np.testing.assert_array_equal(values["tick_ns"], previous["tick_ns"])
        counts, sample = compare_prior(screen, baseline_path, earlier, previous)
        audited.update(counts)
        exceptions.extend(sample)
        physical = screen.partition(values)
        screen.counts["history_intersect_original_candidates"] += int(
            np.count_nonzero(physical["history_valid"] & values["five_frame_candidate"]))
        observed = physical["substep_observed"]
        depth, gap = physical["penetration_substep_m"], physical["clearance_substep_m"]
        positive = observed & (depth > 0)
        depths.extend((depth[positive] * 1000).tolist())
        failure = np.isin(physical["reason"], [Reason.ACTUAL_CONTACT, Reason.ACTUAL_CLEARANCE, Reason.FEEDBACK_INVALID])
        pass_all = physical["physical_valid"]
        substeps.update({
            "positive_contact_substeps": int(positive.sum()),
            "positive_contact_substeps_on_completed_rows": int(np.count_nonzero(positive & pass_all[:, None])),
            "raw_contact_at_least_1mm_substeps": int(np.count_nonzero(positive & (depth >= DYNAMIC_LIMIT_M))),
            "raw_contact_at_least_1mm_substeps_on_completed_rows": int(
                np.count_nonzero(positive & (depth >= DYNAMIC_LIMIT_M) & pass_all[:, None])),
            "dynamic_geometric_or_feedback_failures": int(np.count_nonzero(failure)),
        })
        before, after = previous["physical_valid"], physical["physical_valid"]
        prior_cross.update({
            "both_complete": int(np.count_nonzero(before & after)),
            "only_1mm_complete": int(np.count_nonzero(after & ~before)),
            "only_0mm_complete": int(np.count_nonzero(before & ~after)),
        })
        for reason, n in zip(*np.unique(physical["reason"][previous["reason"] == Reason.ACTUAL_CONTACT],
                                        return_counts=True), strict=True):
            prior_cross[f"old_contact_now_{Reason(reason).name.lower()}"] += int(n)
        if np.any(gap[pass_all] <= -DYNAMIC_LIMIT_M):
            raise ValueError("A completed interval reaches the dynamic geometry cutoff")
        partitions.append(write_tables(out, entry, physical))
    result = physical_manifest(reference, reference_path, robot, screen, partitions, started) | {
        "scope": "DIAGNOSTIC_ONLY_SUBMILLIMETER_SAMPLED_MUJOCO",
        "sampled_clearance_min_m": -DYNAMIC_LIMIT_M, "strict_sampled_clearance_comparison": "greater_than",
        "nominal_clearance_min_m": 0., "dynamic_penetration_limit_mm": DYNAMIC_LIMIT_M * 1000,
        "depth_policy": "Finite contacts with point depth at or above 1 mm require a signed query on the same pair.",
        "parent_physical_sha256": file_sha(baseline_path), "prior_stop_recheck": dict(audited),
        "prior_discrepant_examples": exceptions, "paired_outcomes": dict(prior_cross),
        "contact_substeps_by_outcome": dict(substeps), "positive_contact_depth_mm": statistics(depths),
    }
    path = out / "manifest.json"
    write_json(path, result)
    return {
        "root": root["root"], "split": root["split"], "planned_ticks": root["planned_ticks"],
        "partition_count": len(partitions), "status": "REPLAYED_DIAGNOSTIC_CANDIDATE",
        "physical": indexed(path, result, result["physical_counts"], result["reason_counts"]),
        "reference": files["reference"], "parent_physical": files["physical"],
        "prior_stop_recheck": dict(audited), "prior_discrepant_examples": exceptions,
        "paired_outcomes": dict(prior_cross), "contact_substeps_by_outcome": dict(substeps),
        "wall_seconds": perf_counter() - started,
    }


def sum_counts(entries, extractor):
    result = Counter()
    for entry in entries:
        result.update(extractor(entry))
    return dict(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("cohort", "model", "model-receipt", "out"):
        parser.add_argument(f"--{field}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--root", action="append", help="Select specific signed roots for a diagnostic pilot")
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 13))
    args = parser.parse_args()
    source = load_json(args.cohort)
    if (source["replayed_roots"] != 32 or source["clearance_mm"] != 0
            or source["model_receipt_sha256"] != file_sha(args.model_receipt)
            or source["signed_model_sha256"] != file_sha(args.model)):
        raise ValueError("Expected the sealed 32-root zero-gap candidate and its signed model")
    all_roots = [entry for split in source["splits"].values() for entry in split["roots"]]
    roots = [entry for entry in all_roots if not args.root or entry["root"] in args.root]
    if sum(r["planned_ticks"] for r in all_roots) != 116613 or not roots or (args.root and len(roots) != len(set(args.root))):
        raise ValueError("Input denominator or requested signed root selection differs")
    args.out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as workers:
        futures = {workers.submit(process, root, vars(args)): root for root in roots}
        for future in as_completed(futures):
            root = futures[future]
            try:
                result = future.result()
            except Exception:
                result = {key: root[key] for key in ("root", "split", "planned_ticks")}
                result |= {"status": "FAILED", "error": traceback.format_exc()}
                print(result["error"], flush=True)
            results.append(result)
            print(result["root"], result["status"], result.get("wall_seconds"), flush=True)
    splits = {}
    for key in ("Train", "Validation"):
        entries = sorted((entry for entry in results if entry["split"] == key), key=lambda e: e["root"])
        successful = [entry for entry in entries if entry["status"] == "REPLAYED_DIAGNOSTIC_CANDIDATE"]
        splits[key] = {
            "roots": entries, "planned_ticks": sum(entry["planned_ticks"] for entry in entries),
            "physical": sum_counts(successful, lambda entry: entry["physical"]["counts"]),
            "reason_counts": sum_counts(successful, lambda entry: entry["physical"]["reasons"]),
            "paired_outcomes": sum_counts(successful, lambda entry: entry["paired_outcomes"]),
            "prior_stop_recheck": sum_counts(successful, lambda entry: entry["prior_stop_recheck"]),
            "contact_substeps_by_outcome": sum_counts(successful, lambda entry: entry["contact_substeps_by_outcome"]),
        }
    count = sum(entry["status"] == "REPLAYED_DIAGNOSTIC_CANDIDATE" for entry in results)
    write_json(args.out / "cohort-manifest.json", {
        "schema": SCHEMA, "scope": "DIAGNOSTIC_ONLY", "hardware_authority": False, "formal_coverage_credit": False,
        "signed_model_sha256": SIGNED_SHA, "model_receipt_sha256": file_sha(args.model_receipt),
        "parent_cohort_sha256": file_sha(args.cohort), "parent_cohort": str(args.cohort),
        "source_sha256": file_sha(Path(__file__)), "nominal_clearance_min_mm": 0.,
        "dynamic_penetration_limit_mm": 1., "selected_roots": len(roots), "replayed_roots": count,
        "original_hmb_totals": source["original_hmb_totals"], "wall_seconds": perf_counter() - started, "splits": splits,
    })
    if count != len(roots):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
