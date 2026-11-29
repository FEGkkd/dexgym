#!/usr/bin/env python3
"""Build a post-Wuji diagnostic reference and run sampled MuJoCo physics.

The source reference, human intent, and formal qualification stay in their
parent manifests. The candidate uses the zero signed-gap simulation criterion.
"""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import json
import multiprocessing
from pathlib import Path
import re
from time import perf_counter
import traceback

import numpy as np
import torch

from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import TICK_NS, file_sha, write_json, write_partition
from dexgym.tasks.direct.wholebody_s05.v1.task.physics import signature
from screen_causal_rmb_physics import FIELDS, MAX_STEP_RAD, Reason, SCHEMA, Screen, read_arrays
from sdk_hand_zero_projection import HARD_MAX_JOINT_DELTA_DEG, HandZeroProjection, ZERO_THRESHOLD_MM
from swept_live_guard import SIGNED_SHA, verified_robot


ROOT5 = "capture:b63bc72d2e8b2ee395e966f6"
REFERENCE_SCHEMA = "s05.post_sdk_hand_zero_reference_candidate.v1"
COHORT_SCHEMA = "s05.post_sdk_hand_zero_cohort_candidate.v1"
RECEIPT_FIELDS = (
    "root_tick", "tick_ns", "status", "before_gap_mm", "after_gap_mm",
    "before_pair", "after_pair", "max_joint_delta_deg", "max_tip_shift_mm", "contact_min_mm", "elapsed_s",
    "joint_deltas_deg",
)
PARTITION_METADATA = ("key", "path", "rows", "source_manifest_sha256")
LANES = {"UNAVAILABLE": 0, "UNCHANGED": 1, "REPAIRED": 2, "UNRESOLVED": 3}


def load_json(path):
    return json.loads(path.read_bytes())


def verified_manifest(entry):
    manifest_path = Path(entry["path"])
    if file_sha(manifest_path) != entry["sha256"]:
        raise ValueError(f"Manifest identity mismatch for {manifest_path}")
    return manifest_path, load_json(manifest_path)


def write_tables(directory, entry, values):
    return {name: entry[name] for name in PARTITION_METADATA} | {
        "arrays": write_partition(directory / entry["path"], values),
    }


def statistics(values):
    if not values:
        return {}
    return {name: float(value) for name, value in zip(
        ("p50", "p95", "max"), np.percentile(values, (50, 95, 100)), strict=True)}


class RootProjection:
    def __init__(self, robot):
        self.projector = HandZeroProjection(robot)
        self.warm = deque(maxlen=5)
        self.last_key = self.last_q = None
        self.statuses = Counter()
        self.counts = Counter()
        self.max_delta = []
        self.tip_shift = []

    def partition(self, raw, writer):
        q_raw = np.asarray(raw["q_nominal"])
        n = len(q_raw)
        q_new = np.zeros((n, 54), dtype="<f4")
        qd_new = np.zeros_like(q_new)
        q_mask = np.zeros_like(q_new, dtype=bool)
        qd_mask = np.zeros_like(q_mask)
        code = np.zeros(n, dtype=np.uint8)
        audit_fields = ("before_gap_mm", "after_gap_mm", "max_joint_delta_deg", "max_tip_shift_mm")
        scalar = {key: np.zeros(n, dtype="<f4") for key in audit_fields}
        masks = {key + "_mask": np.zeros(n, dtype=bool) for key in audit_fields}
        for i, original in enumerate(q_raw):
            key = (int(raw["tick_ns"][i]), int(raw["generation"][i]), int(raw["segment"][i]))
            if self.last_key is None or (key[0] - TICK_NS, *key[1:]) != self.last_key:
                self.warm.clear()
                self.last_q = None
            self.last_key = key
            meta = {"status": "NO_VALID_NOMINAL"}
            outcome, q = "UNAVAILABLE", None
            if raw["joint_valid"][i] and raw["start_active"][i] and raw["nominal_valid"][i]:
                self.counts["original_nominal_rows"] += 1
                if not raw["q_nominal_mask"][i].all():
                    raise ValueError("Original nominal validity disagrees with the named joint mask")
                q, meta = self.projector.project(original, warm_starts=tuple(reversed(self.warm)))
                outcome = "UNRESOLVED" if q is None else ("UNCHANGED" if np.array_equal(q, original) else "REPAIRED")
            for field in audit_fields:
                value = meta.get(field)
                if value is not None:
                    scalar[field][i] = value
                    masks[field + "_mask"][i] = True
            if meta.get("before_gap_mm") is not None and meta["before_gap_mm"] < 0:
                self.counts["original_static_penetration_rows"] += 1
            if q is not None:
                if not np.array_equal(q[:14], original[:14]) or meta["after_gap_mm"] < ZERO_THRESHOLD_MM:
                    raise ValueError("Projection changed arm axes or returned a strictly negative clearance")
                q_new[i], q_mask[i] = q, True
                if self.last_q is not None:
                    qd_new[i] = (q.astype(np.float64) - self.last_q) / (TICK_NS * 1e-9)
                    qd_mask[i] = True
                self.last_q = q_new[i].astype(np.float64)
                delta = self.last_q - original
                self.warm.append(delta)
                if outcome == "REPAIRED":
                    self.max_delta.append(meta["max_joint_delta_deg"])
                    self.tip_shift.append(meta["max_tip_shift_mm"])
            else:
                self.warm.clear()
                self.last_q = None
            code[i] = LANES[outcome]
            self.statuses[meta["status"]] += 1
            self.counts[outcome] += 1
            writer.writerow({
                "root_tick": raw["root_tick_index"][i], "tick_ns": key[0],
                **{field: meta.get(field) for field in RECEIPT_FIELDS[2:-1]},
                "joint_deltas_deg": json.dumps(meta.get("joint_deltas_deg") or {}, sort_keys=True),
            })
        return raw | {
            "q_nominal_original": q_raw, "q_nominal_original_mask": raw["q_nominal_mask"],
            "source_nominal_valid": raw["nominal_valid"], "projection_status": code,
            "q_nominal": q_new, "q_nominal_mask": q_mask, "nominal_valid": q_mask.all(axis=1),
            "qd_nominal": qd_new, "qd_nominal_mask": qd_mask,
            **scalar, **masks,
        }


def physical_manifest(source, source_path, robot, screen, partitions, started):
    planned = source["planned_ticks"]
    if planned != sum(screen.reason_counts.values()) or planned != sum(entry["rows"] for entry in partitions):
        raise ValueError("Sampled physics did not preserve the root denominator")
    return {
        "schema": SCHEMA, "scope": "DIAGNOSTIC_ONLY_ZERO_GAP_SAMPLED_MUJOCO",
        "root": source["root"], "split": source["split"],
        "formal_coverage_credit": False, "continuous_path_proof": False, "hardware_authority": False,
        "candidate_manifest_sha256": file_sha(source_path), "signed_model_sha256": SIGNED_SHA,
        "servo_signature": signature(robot, screen.profile), "source_denominators": source["denominators"],
        "planned_ticks": planned, "partitions": partitions,
        "reason_ids": {item.name: item.value for item in Reason}, "reason_counts": dict(screen.reason_counts),
        "physical_counts": dict(screen.counts),
        "minimum_observed_clearance_m_capped_at_5mm": screen.observed_minimum_gap,
        "command_max_step_rad": MAX_STEP_RAD.tolist(), "sampled_clearance_min_m": screen.sampled_clearance_m,
        "actual_timing": "q_actual after sampled interval; q_start before interval",
        "reset_semantics": "same-source reset to the next eligible reference and zero initial velocity",
        "wall_s": perf_counter() - started,
    }


def indexed(path, manifest, counts, reasons=None):
    return {
        "path": str(path), "sha256": file_sha(path), "counts": counts, "reasons": reasons,
        "denominators": manifest.get("source_denominators", manifest.get("denominators")),
    }


def process_root(spec, options):
    torch.set_num_threads(1)
    start = perf_counter()
    source_path, source = verified_manifest(spec["manifests"]["reference"])
    old_physical_path, old_physical = verified_manifest(spec["manifests"]["physical"])
    root = source["root"]
    if (root, source["split"], source["planned_ticks"]) != (spec["root"], spec["split"], spec["planned_ticks"]):
        raise ValueError("Cohort and reference disagree on source identity")
    if old_physical["candidate_manifest_sha256"] != file_sha(source_path):
        raise ValueError("Original replay points to a different reference")
    model_identity = load_json(options["model_receipt"])["model_identity"]["signed"]
    robot = verified_robot(options["model"], SIGNED_SHA, model_identity)
    if SIGNED_SHA != source["signed_model_sha256"] or list(robot.names) != source["joint_names"]:
        raise ValueError("Post-Wuji projection changed the model or the named joint ordering")
    base = options["out"] / "attempts" / root.removeprefix("capture:")
    ref_dir, physical_dir = base / "reference", base / "physical"
    ref_dir.mkdir(parents=True, exist_ok=False)
    physical_dir.mkdir()
    projector = RootProjection(robot)
    screen = Screen(robot, sampled_clearance_m=ZERO_THRESHOLD_MM / 1000)
    for field in ("root", "split", "planned_ticks", "signed_model_sha256"):
        if old_physical[field] != source[field]:
            raise ValueError(f"Historical data and its replay disagree on {field}")
    for field in PARTITION_METADATA:
        if [part[field] for part in old_physical["partitions"]] != [part[field] for part in source["partitions"]]:
            raise ValueError(f"Historical data and its replay disagree on partition {field}")
    if (old_physical["servo_signature"]["sha256"] != signature(robot, screen.profile)["sha256"]
            or old_physical["command_max_step_rad"] != MAX_STEP_RAD.tolist()
            or old_physical["sampled_clearance_min_m"] != robot.clearance_m):
        raise ValueError("The historical paired replay must have the signed Servo, command limits, and original clearance")
    matched_raw = options["raw_zero_all"] or options["raw_zero_root"] == root
    raw_zero = Screen(robot, sampled_clearance_m=ZERO_THRESHOLD_MM / 1000) if matched_raw else None
    raw_dir = base / "raw_zero_physical"
    if raw_zero is not None:
        raw_dir.mkdir()
    refs, physical, raw_parts = [], [], []
    log_path = ref_dir / "projection.csv.gz"
    with gzip.open(log_path, "wt", encoding="utf-8", newline="") as log:
        writer = csv.DictWriter(log, fieldnames=RECEIPT_FIELDS)
        writer.writeheader()
        for entry in source["partitions"]:
            raw = read_arrays(source_path.parent, entry, (*FIELDS, "q_nominal_mask", "root_tick_index", "five_frame_candidate"))
            corrected = projector.partition(raw, writer)
            refs.append(write_tables(ref_dir, entry, corrected))
            rows = screen.partition(corrected)
            screen.counts["history_intersect_original_candidates"] += int(
                np.count_nonzero(rows["history_valid"] & raw["five_frame_candidate"]))
            physical.append(write_tables(physical_dir, entry, rows))
            if raw_zero is not None:
                raw_rows = raw_zero.partition(raw)
                raw_zero.counts["history_intersect_original_candidates"] += int(
                    np.count_nonzero(raw_rows["history_valid"] & raw["five_frame_candidate"]))
                raw_parts.append(write_tables(raw_dir, entry, raw_rows))
    if sum(projector.statuses.values()) != source["planned_ticks"]:
        raise ValueError("Post-Wuji projection did not preserve the root denominator")
    reference = {
        "schema": REFERENCE_SCHEMA, "scope": "DIAGNOSTIC_ONLY", "root": root, "split": source["split"],
        "planned_ticks": source["planned_ticks"], "denominators": source["denominators"],
        "joint_names": source["joint_names"], "signed_model_sha256": SIGNED_SHA,
        "parent_reference": {"path": str(source_path), "sha256": file_sha(source_path)},
        "human_intent_and_original_sdk_outputs": "parent_reference immutable partitions, keyed by root_tick_index",
        "candidate_clearance_mm": ZERO_THRESHOLD_MM, "hand_joint_change_cap_deg": HARD_MAX_JOINT_DELTA_DEG,
        "formal_coverage_credit": False, "training_authority": False, "partitions": refs,
        "projection_status_ids": LANES, "row_counts": dict(projector.counts),
        "solver_status_counts": dict(projector.statuses),
        "corrected_max_joint_change_deg": statistics(projector.max_delta),
        "corrected_max_tip_shift_mm": statistics(projector.tip_shift),
        "projection_log": {"path": "projection.csv.gz", "sha256": file_sha(log_path)},
    }
    ref_path = ref_dir / "manifest.json"
    write_json(ref_path, reference)
    result = physical_manifest(reference, ref_path, robot, screen, physical, start)
    result_path = physical_dir / "manifest.json"
    write_json(result_path, result)
    indexes = {
        "reference": indexed(ref_path, reference, reference["row_counts"]),
        "physical": indexed(result_path, result, result["physical_counts"], result["reason_counts"]),
        "parent_reference": spec["manifests"]["reference"],
        "parent_physical": spec["manifests"]["physical"],
    }
    if raw_zero is not None:
        raw_result = physical_manifest(source, source_path, robot, raw_zero, raw_parts, start)
        raw_result_path = raw_dir / "manifest.json"
        write_json(raw_result_path, raw_result)
        indexes["raw_zero_physical"] = indexed(
            raw_result_path, raw_result, raw_result["physical_counts"], raw_result["reason_counts"])
    receipt = {
        "root": root, "split": source["split"], "planned_ticks": source["planned_ticks"],
        "partition_count": len(refs), "status": "REPLAYED_DIAGNOSTIC_CANDIDATE", "manifests": indexes,
        "wall_seconds": perf_counter() - start, "old_physical_scope": old_physical.get("scope"),
        "old_physical_path": str(old_physical_path),
    }
    write_json(base / "receipt.json", receipt)
    return receipt


def summarize(entries, name):
    totals = Counter()
    reasons = Counter()
    for entry in entries:
        manifest = entry.get("manifests", {}).get(name)
        if manifest is not None:
            totals.update(manifest.get("counts") or {})
            reasons.update(manifest.get("reasons") or {})
    return {"counts": dict(totals), "reasons": dict(reasons)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "model", "model-receipt", "out"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--root", help="Run one signed root as an isolated pilot")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--raw-zero-root", help="Replay this signed root without projection at the same 0 mm threshold")
    comparison.add_argument("--raw-zero-all", action="store_true", help="Replay all selected roots without projection at the same 0 mm threshold")
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=2)
    args = parser.parse_args()
    cohort = load_json(args.cohort)
    if (file_sha(args.model_receipt) != cohort["frozen_input_sha256"]["model_receipt"]
            or file_sha(args.model) != cohort["frozen_input_sha256"]["model"]):
        raise ValueError("The model or include/mesh receipt differs from the frozen cohort")
    roots = [root for split in cohort["splits"].values() for root in split["roots"]]
    identities = {entry["root"] for entry in roots}
    if len(roots) != 32 or len(identities) != 32 or not all(re.fullmatch("capture:[0-9a-f]{24}", k) for k in identities):
        raise ValueError("Expected the frozen 32-source cohort")
    if Counter(root["split"] for root in roots) != {"Train": 24, "Validation": 8}:
        raise ValueError("The frozen Train/Validation split differs")
    if sum(root["planned_ticks"] for root in roots) != 116613 or sum(root["partition_count"] for root in roots) != 308:
        raise ValueError("The frozen planned denominator or partition count differs")
    if args.root is not None:
        roots = [entry for entry in roots if entry["root"] == args.root]
    if not roots or (args.raw_zero_root and args.raw_zero_root not in {entry["root"] for entry in roots}):
        raise ValueError("Requested comparison root is outside the selected cohort")
    args.out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = {pool.submit(process_root, spec, vars(args)): spec for spec in roots}
        for future in as_completed(tasks):
            spec = tasks[future]
            try:
                result = future.result()
            except Exception:
                result = {key: spec[key] for key in ("root", "split", "planned_ticks", "partition_count")}
                result |= {"status": "FAILED", "error": traceback.format_exc()}
                print(result["error"], flush=True)
            results.append(result)
            print(result["root"], result["status"], result.get("wall_seconds"), flush=True)
    splits = {}
    for key in ("Train", "Validation"):
        entries = sorted((entry for entry in results if entry["split"] == key), key=lambda entry: entry["root"])
        splits[key] = {
            "roots": entries, "planned_ticks": sum(entry["planned_ticks"] for entry in entries),
            **{name: summarize(entries, name) for name in ("reference", "physical", "parent_physical", "raw_zero_physical")},
        }
    code = Path(__file__).parent
    manifest = {
        "schema": COHORT_SCHEMA, "scope": "DIAGNOSTIC_ONLY", "formal_training_qualified": False,
        "formal_coverage_credit": False, "hardware_authority": False, "clearance_mm": ZERO_THRESHOLD_MM,
        "source_cohort": {"path": str(args.cohort), "sha256": file_sha(args.cohort)},
        "signed_model_sha256": SIGNED_SHA, "model_receipt_sha256": file_sha(args.model_receipt),
        "original_hmb_totals": cohort["original_hmb_totals"],
        "signed_split": {"Train": 24, "Validation": 8}, "selected_roots": len(roots),
        "replayed_roots": sum(entry["status"] == "REPLAYED_DIAGNOSTIC_CANDIDATE" for entry in results),
        "wall_seconds": perf_counter() - started, "splits": splits,
        "source_sha256": {name: file_sha(code / name) for name in (
            "reprocess_sdk_hand_zero.py", "sdk_hand_zero_projection.py", "screen_causal_rmb_physics.py")},
    }
    write_json(args.out / "cohort-manifest.json", manifest)
    if manifest["replayed_roots"] != len(roots):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
