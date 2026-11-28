#!/usr/bin/env python3
"""Check the evidence-bound S0-5 simulation training readiness snapshot."""

import argparse
import hashlib
import json
from pathlib import Path
import re


REPO = Path(__file__).resolve().parents[2]
REPORT = Path("docs/s0-5/evidence/pretraining_readiness/readiness_gate.json")
DCR = {
    "DCR-010": Path("docs/s0-5/dcr/DCR-010_offline_rmb_first.md"),
    "DCR-011": Path("docs/s0-5/dcr/DCR-011_native_rmb_pretraining_candidate.md"),
}
HMB_EVIDENCE = REPORT.parent / "hmb-audit.json"
HMB_PLAN = Path("docs/s0-5/evidence/P01_E_E1/production_plan.json")
HMB_PLAN_SHA = "0f94b842e2558ec04da257aff94d469ae9b965968fff1a4593382fc2eea09404"
SCHEMA = "S05_PRETRAINING_READINESS_GATE"
GATES = (
    "Data Provenance", "Native Teleop Parity", "START & Intent", "Hand Geometry",
    "Robot Model", "Full-Body Execution", "Safety & Physics", "RMB Quality",
    "Coverage", "Train/Val Isolation", "Reward", "Environment", "World Model",
    "Independent Review",
)
STATUS = {"PASS", "FAIL", "UNKNOWN", "NOT_APPLICABLE"}
SPLITS = {
    "Train": {"roots": 24, "partitions": 228, "planned": 86_338, "joint_valid": 85_382, "five_candidates": 82_559},
    "Validation": {"roots": 8, "partitions": 80, "planned": 30_275, "joint_valid": 29_150, "five_candidates": 28_237},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sealed_path(root, name):
    path = root / name
    require(path.resolve().is_relative_to(root.resolve()) and not Path(name).is_absolute(), f"Evidence escaped root: {name}")
    return path


def verify_evidence(root, evidence):
    require(set(evidence) == {"path", "sha256", "kind"}, "Missing evidence identity or unknown field")
    require(evidence["kind"] in {"RUN", "REVIEW", "APPROVAL", "DESIGN"}, "Invalid evidence kind")
    require(re.fullmatch("[0-9a-f]{64}", evidence["sha256"]), "Invalid evidence SHA-256")
    path = sealed_path(root, evidence["path"])
    require(digest(path) == evidence["sha256"], f"Evidence SHA-256 differs: {path}")


def check_coverage(coverage):
    require(coverage.keys() == SPLITS.keys(), "Coverage requires both original splits")
    for split, expected in SPLITS.items():
        row = coverage[split]
        require(all(type(row[key]) is int and row[key] == count for key, count in expected.items()),
                f"Original HMB denominators differ for {split}")
        active, five = row["active_54dof"], row["eligible_five"]
        require(type(active) is int and 0 <= active <= row["joint_valid"], f"Invalid active numerator: {split}")
        require(type(five) is int and 0 <= five <= min(active, row["five_candidates"]), f"Invalid history numerator: {split}")
        require(100 * active >= 85 * row["joint_valid"], f"{split} active coverage below 85%")
        require(100 * five >= 70 * row["five_candidates"], f"{split} history coverage below 70%")


def check_split_identity(roots):
    require(roots.keys() == SPLITS.keys(), "Split registry must name Train and Validation")
    seen = set()
    for split, expected in SPLITS.items():
        rows = roots[split]
        unique = set(rows)
        require(len(unique) == len(rows) == expected["roots"] and not seen.intersection(unique),
                f"Duplicated, overlapping or missing roots in {split}")
        seen.update(unique)


def check_hmb_provenance(root, row):
    evidence = [item for item in row["evidence"] if item["kind"] == "RUN"]
    require(len(evidence) == 1 and Path(evidence[0]["path"]) == HMB_EVIDENCE,
            "G0 requires the original HMB audit receipt")
    audit = json.loads((root / HMB_EVIDENCE).read_bytes())
    require(audit["scope"] == "ORIGINAL_HMB_READ_ONLY_AUDIT" and audit["rmb_coverage_authority"] is False,
            "Incorrect G0 receipt scope")
    require(audit["input_sha256"]["hmb_manifest"] ==
            "e63df2698feb812bc300593d9bf8d1ad3dcae1d2dc59aa4d3a3dfa96851d8074", "Original HMB is not bound")
    require(audit["train_validation_root_overlap"] == 0 and audit["train_validation_raw_digest_overlap"] == 0
            and audit["raw_asset_digests_checked"] >= 128, "Incomplete provenance or cross-split alias")
    require({key: value["totals"] for key, value in audit["splits"].items()} == SPLITS, "G0 denominator changed")
    plan = root / HMB_PLAN
    require(digest(plan) == audit["input_sha256"]["plan"] == HMB_PLAN_SHA, "Original signed plan is not bound")
    source_rows = {source["root"]: source for source in json.loads(plan.read_bytes())["sources"]}
    split_roots = {key: list(value["by_root"]) for key, value in audit["splits"].items()}
    check_split_identity(split_roots)
    for split, receipt in audit["splits"].items():
        for identifier, row in receipt["by_root"].items():
            source = source_rows.get(identifier)
            require(source is not None and (source["split"], source["planned_ticks"], source["partitions"]) ==
                    (split, row["planned"], row["partitions"]), f"Original source identity differs: {identifier}")


def inspect_snapshot(root, snapshot):
    require(snapshot["schema"] == SCHEMA, "Unexpected readiness schema")
    require(snapshot["training_authorized"] is False, "This checker cannot authorize training")
    require(snapshot["hardware_authorized"] is False, "This checker cannot authorize hardware")
    require({key: digest(root / path) for key, path in DCR.items()} == snapshot["design_sha256"],
            "Candidate DCR bytes differ from the reviewed snapshot")
    gates = snapshot["gates"]
    require(set(gates) == {f"G{index}" for index in range(len(GATES))}, "Gate set differs")
    require(snapshot["scope"] == "MUJOCO_SIMULATION_ONLY" and snapshot["anatomical_wrist_palm"] == "UNKNOWN",
            "Simulation-only and wrist/palm qualifiers required")
    require(snapshot["data_contract_approval"] ==
            {key: "PENDING_HUMAN_REVIEW" for key in DCR}, "This snapshot has no approved scoring or release contract")
    for index, name in enumerate(GATES):
        row = gates[f"G{index}"]
        require(row["name"] == name and row["status"] in STATUS and row["reason"].strip(), f"Invalid gate G{index}")
        require(row["qualification"] in {"HMB_SOURCE_ONLY", "DIAGNOSTIC_ONLY", "NONE"},
                f"Invalid qualification G{index}")
        for evidence in row["evidence"]:
            verify_evidence(root, evidence)
        if row["status"] == "PASS":
            require(index == 0 and row["qualification"] == "HMB_SOURCE_ONLY",
                    f"Diagnostic evidence cannot pass G{index}")
            check_hmb_provenance(root, row)
    blocked = [f"G{index}" for index in range(len(GATES)) if gates[f"G{index}"]["status"] != "PASS"]
    status = "PRETRAINING_BLOCKED"
    require(snapshot["status"] == status, "Claimed readiness status differs from computed status")
    return {"status": status, "blocking_gates": blocked, "training_authorized": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=REPO / REPORT)
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()
    result = inspect_snapshot(REPO, json.loads(args.snapshot.read_bytes()))
    print(json.dumps(result, ensure_ascii=False))
    if args.require_ready and result["status"] != "TRAINING_READY_FOR_HUMAN_APPROVAL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
