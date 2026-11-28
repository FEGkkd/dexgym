#!/usr/bin/env python3
"""Recompute the signed HMB denominators and source separation without deriving targets."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from dexgym.tasks.direct.wholebody_s05.hmb_reader import HMBReader, SIMULATED
from dexgym.tasks.direct.wholebody_s05.v1.rmb.mapping import order_for_sdk
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha, write_json
from hmb_cohort import IDENTITIES, cohort
from home_anchored_start_anchor import hmb_five_rows, role_identity
from summarize_teleop_parity_hand_slices import RULES, SIDES, STATIC, from_input, margin, rapid_runs, stable_runs


def read_gestures(data, meta, sources):
    order_by_version = {(row["stream"], row["version"]): order_for_sdk(row) for row in meta["topologies"]
                        if row["stream"] in ("manus_left", "manus_right")}
    versions = meta["dictionary"]["topology_id"]
    for index, tick in enumerate(data["tick_ns"]):
        indices = data["source_index"][index, :2, 0]
        valid = (data["pose_valid"][index, :2] & (indices >= 0)
                 & (data["capture_bounds_ns"][index, :2, 1] <= tick)
                 & (data["arrival_bounds_ns"][index, :2, 1] <= data["cutoff_ns"][index]))
        record = {"tick_ns": int(tick),
                  "source_index": [role_identity(sources[j]) if use else None for j, use in zip(indices, valid)],
                  "hands": [None, None]}
        if valid.any():
            order = [order_by_version[f"manus_{side}", versions[int(code)]] if use else []
                     for side, code, use in zip(SIDES, data["topology_id"][index, :2], valid)]
            record["hands"] = from_input({"common": data["sdk_common_pose"][index, :2, :, :3].tolist(),
                                          "order": order, "pose_valid": valid})
        yield record


def gesture_counts(rows):
    hands = [row["hands"] for row in rows]
    results = {}
    for name in STATIC:
        sides = ("both",) if name == "asymmetric_hands" else SIDES
        results[name] = {}
        for side in sides:
            values = [margin(name, pair, side) for pair in hands]
            valid = [value is not None and value >= 0 for value in values]
            results[name][side] = {"pose_supported": sum(value is not None for value in values),
                                   "matching_ticks": sum(valid),
                                   "runs": sum(1 for _ in stable_runs(rows, valid, side))}
    results["rapid_repeated_open_close"] = {
        side: {"runs": sum(1 for _ in rapid_runs(rows, hands, side))} for side in SIDES
    }
    return results


def audit(docs, products, registry, *, scan_gestures=False):
    identity = cohort(docs, registry_path=registry, verify_assets=True)
    original = docs / "evidence"
    records = map(json.loads, registry.read_text(encoding="utf-8").splitlines())
    roles = {row["id"]: row["canonical_uri"] for row in records if "canonical_uri" in row}
    keys = {part["key"]: source["root"] for source in identity["selected_roots"]
            for part in source["hmb_partitions"]}
    rows = {}
    physical_inputs = {}
    gestures = {}
    for split, signed in identity["signed_cohort_denominator"].items():
        reader = HMBReader(*(original / IDENTITIES[name][0] for name in ("hmb_manifest", "plan", "config")),
                           products, split, SIMULATED)
        split_rows = defaultdict(lambda: {"partitions": 0, "planned": 0, "joint_valid": 0, "five_candidates": 0})
        gesture_rows = defaultdict(list)
        for key in reader.keys():
            data, meta, sources, _ = reader.read(key, raw_assets=roles)
            root = meta["identity"]["root_episode_id"]
            if root != keys[key]:
                raise ValueError(f"Unexpected source root in {key}")
            row = split_rows[root]
            row["partitions"] += 1
            row["planned"] += len(data["tick_ns"])
            row["joint_valid"] += int(np.count_nonzero(data["joint_valid"]))
            row["five_candidates"] += int(np.count_nonzero(hmb_five_rows(data)))
            if scan_gestures:
                gesture_rows[root].extend(read_gestures(data, meta, sources))
            for item in sources:
                record = item["record"]
                digest = record["asset_sha256"]
                previous = physical_inputs.setdefault(digest, split)
                if previous != split:
                    raise ValueError("One raw asset crosses Train/Validation")
        totals = {key: sum(root[key] for root in split_rows.values())
                  for key in ("partitions", "planned", "joint_valid", "five_candidates")}
        totals["roots"] = len(split_rows)
        if (totals["roots"], totals["partitions"], totals["planned"]) != (
                signed["roots"], signed["partitions"], signed["planned_ticks"]):
            raise ValueError(f"Actual HMB denominators differ for {split}")
        manifest = reader.manifest["counts"][split]["counts"]
        if totals["joint_valid"] != manifest["causal.joint_valid"]:
            raise ValueError(f"Joint validity differs from original HMB counts for {split}")
        rows[split] = {"totals": totals, "by_root": dict(split_rows)}
        if scan_gestures:
            gestures[split] = {root: gesture_counts(ticks) for root, ticks in gesture_rows.items()}
    if set(rows["Train"]["by_root"]) & set(rows["Validation"]["by_root"]):
        raise ValueError("Root crosses Train/Validation")
    if sum(row["totals"]["five_candidates"] for row in rows.values()) != 110_796:
        raise ValueError("Original five-frame candidate count differs")
    return {"scope": "ORIGINAL_HMB_READ_ONLY_AUDIT", "rmb_coverage_authority": False,
            "registry_sha256": file_sha(registry), "input_sha256": identity["identity_sha256"],
            "raw_asset_digests_checked": len(physical_inputs), "splits": rows,
            "train_validation_root_overlap": 0, "train_validation_raw_digest_overlap": 0,
            **({"gesture_audit": {"scope": "READ_ONLY_FIXED_50HZ_SOURCE_PROXIES", "rules": RULES, "splits": gestures,
                                 "selection_or_fitting_authority": False}} if scan_gestures else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("docs", "products", "registry", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--scan-gestures", action="store_true")
    args = parser.parse_args()
    write_json(args.out, audit(args.docs, args.products, args.registry, scan_gestures=args.scan_gestures))


if __name__ == "__main__":
    main()
