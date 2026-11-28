#!/usr/bin/env python3
"""Re-prove the terminal unchanged command envelope offline at three bounded depths."""

import argparse
import gzip
import json
from pathlib import Path
from time import monotonic_ns

import numpy as np

from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha, write_json
from swept_live_guard import Reason, verified_robot
from swept_live_guard_v2 import SweptEnvelopeV2


def audit(args):
    receipt_path, ledger = args.run / "receipt.json", args.run / "physical.jsonl.gz"
    receipt = json.loads(receipt_path.read_bytes())
    if (receipt["scope"] != "DIAGNOSTIC_ONLY" or receipt["artifact_sha256"][ledger.name] != file_sha(ledger)
            or receipt["asset_sha256"]["model-receipt"] != file_sha(args.model_receipt)):
        raise ValueError("Terminal hold input differs from the signed diagnostic")
    identity = json.loads(args.model_receipt.read_bytes())["model_identity"]["signed"]
    robot = verified_robot(args.model, identity["xml_sha256"], identity)
    with gzip.open(ledger, "rt", encoding="utf-8") as stream:
        terminal = next(row for row in map(json.loads, stream) if
                        row.get("hold_proof") == "SWEEP_UNPROVEN" and "HOLD_INFEASIBLE" in (row.get("reason") or ""))
    states = np.asarray(terminal["pre_issue_snapshot"], dtype=float)
    low, high = states.min(axis=0), states.max(axis=0)
    results = []
    for depth in (24, 32, 40):
        sweep = SweptEnvelopeV2(robot, max_depth=depth, max_queries=8191)
        start = monotonic_ns()
        status = sweep.prove(low, high, start + 2_000_000_000)
        metrics = sweep.last_metrics
        indices = set(metrics["unresolved_pair_indices"])
        if metrics["witness_pair_index"] is not None:
            indices.add(metrics["witness_pair_index"])
        results.append({"depth_limit": depth, "result": status.name, "metrics": metrics,
                        "elapsed_ns": monotonic_ns() - start,
                        "geometry_pairs": {str(i): [robot.model.geom(int(g)).name for g in robot.collision_pairs[i]]
                                           for i in sorted(indices)}})
        if status in (Reason.PERMIT, Reason.COLLISION):
            break
    write_json(args.out, {"scope": "READ_ONLY_DIAGNOSTIC", "physical_substeps": 0,
               "run_receipt_sha256": file_sha(receipt_path), "ledger_sha256": file_sha(ledger),
               "model_sha256": identity["xml_sha256"], "clearance_m": robot.clearance_m,
               "tick_ns": terminal["tick_ns"], "control_ns": terminal["control_ns"],
               "substep": terminal["substep"], "result": results,
               "interpretation": "The envelope may contain joint combinations not observed in MuJoCo."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "model", "model-receipt", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    audit(parser.parse_args())
