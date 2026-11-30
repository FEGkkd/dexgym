"""Verify actual capacity, paired physics and learning evidence before launch."""

import argparse
from ctypes import c_float
from pathlib import Path

from .formal_train import ENV_COUNTS, config_identity, read, sha
from .formal_physics import add_simulation_tolerance_argument, penetration_limit_m
from ..v1.learning.train import json_file


def verify(args):
    chosen = read(args.optimizer)
    matched = read(args.paired)
    profile_mm = args.max_penetration_mm
    limit_m = penetration_limit_m(profile_mm)
    # The receipts serialize float32 measurements after the native signed check.
    reported_limit_m = None if limit_m is None else c_float(limit_m).value
    if chosen.get("experiment_scope") != "PRE_FLIGHT_CAPACITY_ONLY" or chosen["actual_envs"] != 4096:
        raise ValueError("The probe must have 4096 actual parallel worlds")
    if not all(chosen.get(f"{name}_updates", 0) >= 1 for name in ("world_model", "actor", "critic")):
        raise ValueError("The candidate probe did not actually update all three networks")
    if chosen.get("actor_checkpoint_reload_exact") is not True or chosen.get("config_sha256") != config_identity():
        raise ValueError("Probe checkpoint or configuration is missing")
    if matched.get("passed") is not True or matched.get("evidence_kind") != "ACTUAL_MUJOCO_CPU_WARP_PAIRED":
        raise ValueError("Matched CPU/Warp and B0 equivalence must pass")
    if chosen["evidence"].get("max_penetration_mm") != profile_mm or matched.get("max_penetration_mm") != profile_mm:
        raise ValueError("Optimizer and paired physics probes must use the requested contact profile")
    library_sha = chosen["evidence"]["geometry_library"]
    if profile_mm is not None and matched.get("geometry_library_sha256") != library_sha:
        raise ValueError("Paired probe and optimizer probe must use the same geometry binary")
    physical = {}
    for n in ENV_COUNTS:
        path = args.capacity_dir / f"exact-{n}.json"
        d = read(path)
        if d.get("evidence_kind") != "ACTUAL_MUJOCO" or d["envs"] != n or d["device"] != "cuda:0":
            raise ValueError(f"Missing physical scale evidence at {n} worlds")
        if d.get("max_penetration_mm") != profile_mm:
            raise ValueError(f"The contact profile for {n} worlds differs")
        if profile_mm is not None and d.get("geometry_library_sha256") != library_sha:
            raise ValueError(f"The geometry binary for {n} worlds differs")
        for row in d["steps"]:
            gap = row["minimum_gap_m"]
            within_profile = (gap > -.001 if reported_limit_m is None
                              else gap >= -reported_limit_m
                              and row["max_measured_contact_depth_m"] <= reported_limit_m)
            if (row["planned_transitions"] != n or row["accepted_transitions"] != n
                    or row["actual_substeps"] != 10 * n or row["hard_stops"] or row["hold"]
                    or not within_profile):
                raise ValueError(f"A required {n}-world physical qualification failed")
        physical[str(n)] = {"sha256": sha(path), "actual_substeps": d["actual_substeps"],
                            "actual_transitions": d["actual_transitions"], "seconds": d["seconds"]}
    train, valid = [read(args.catalog / split / "manifest.json") for split in ("train", "validation")]
    sources = lambda manifest: {row["source_ids_sha256"] for row in manifest["roots"]}
    if len(sources(train)) != 24 or len(sources(valid)) != 8 or sources(train) & sources(valid):
        raise ValueError("Raw Train and Validation source lineage is not disjoint")
    evidence = chosen["evidence"]
    held = set(evidence["train_wm_holdout"])
    source_digests = {row["root"]: row["source_ids_sha256"] for row in train["roots"]}
    if (len(held) != 2 or not held <= source_digests.keys() or evidence["servo"] != train["servo_signature_sha256"]
            or evidence["train_catalog"] != sha(args.catalog / "train" / "manifest.json")):
        raise ValueError("Optimizer probe inputs differ from the verified data and Servo")
    return {
        "complete_experiment_preflight": True, "actual_envs": 4096,
        "scope": "AUTHORIZED_CANDIDATE_SIMULATION_ONLY", "world_model_qualified": False,
        "max_penetration_mm": profile_mm,
        "config_sha256": config_identity(), "physical_scale": physical,
        "paired_receipt_sha256": sha(args.paired), "optimizer_receipt_sha256": sha(args.optimizer),
        "train_catalog": evidence["train_catalog"], "validation_catalog": sha(args.catalog / "validation" / "manifest.json"),
        "model": evidence["model"], "servo": evidence["servo"], "geometry_library": evidence["geometry_library"],
        "train_wm_holdout_source_hashes": {root: source_digests[root] for root in sorted(held)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "capacity_dir", "optimizer", "paired", "output"):
        parser.add_argument("--" + name.replace("_", "-"), required=True, type=Path)
    add_simulation_tolerance_argument(parser)
    args = parser.parse_args()
    result = verify(args)
    if args.output.exists():
        raise FileExistsError(args.output)
    json_file(args.output, result)
    print(sha(args.output), flush=True)


if __name__ == "__main__":
    main()
