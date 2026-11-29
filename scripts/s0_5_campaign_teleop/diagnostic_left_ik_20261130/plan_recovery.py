"""Rebuild the frozen original-START left-only HOLD replay plan from its evidence."""
from pathlib import Path
import sys

import numpy as np

from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha, write_json
from hold_common import left_only, roots, rows_of
from reprocess_sdk_hand_zero import load_json


def main(witness, parent, out):
    cohort = parent / "cohort-manifest.json"
    audit = witness / "left-hold-summary.json"
    report = load_json(audit)
    if report["parent_cohort_manifest_sha256"] != file_sha(cohort):
        raise ValueError("The alternate-IK scan belongs to a different cohort")
    expected = report["exact_static_scan"]["exact_5"]
    jobs = []
    for record in roots(parent):
        suffix = record["root"].removeprefix("capture:")
        static = witness / suffix / "static.npz"
        if not static.is_file():
            continue
        with np.load(static, allow_pickle=False) as scan:
            ids = scan["row"][scan["exact_5"]]
            ticks = scan["tick_ns"][scan["exact_5"]]
        if not len(ids):
            continue
        native, meta = rows_of(record)
        if not left_only(native, meta)[ids].all() or not native["wrist_reach_allowed"][ids].all():
            raise ValueError(f"Unqualified left-arm witness in {record['root']}")
        np.testing.assert_array_equal(native["tick_ns"][ids], ticks)
        discontinuity = (
            (np.diff(native["tick_ns"]) != 20_000_000)
            | (np.diff(native["segment"]) != 0)
            | (np.diff(native["generation"]) != 0)
        )
        cuts = np.r_[0, np.flatnonzero(discontinuity) + 1, len(native["tick_ns"])]
        touched = np.unique(np.searchsorted(cuts, ids, side="right") - 1)
        spans = [[int(cuts[i]), int(cuts[i + 1])] for i in touched]
        receipt = {
            "root": record["root"], "split": record["split"], "eligible_count": len(ids),
            "simulation_blocks": spans, "rows_in_blocks": sum(stop - start for start, stop in spans),
            "static_npz": str(static), "static_sha256": file_sha(static),
            "native_sha256": record["manifests"]["native"]["sha256"],
            "physical_sha256": record["manifests"]["physical"]["sha256"],
        }
        (out / suffix).mkdir(parents=True, exist_ok=False)
        write_json(out / suffix / "job.json", receipt)
        jobs.append(receipt)
    if sum(j["eligible_count"] for j in jobs) != expected:
        raise ValueError("The complete alternate-IK witness population was not found")
    write_json(out / "plan.json", {
        "scope": "DIAGNOSTIC_ONLY", "input_cohort_sha256": file_sha(cohort),
        "hold_audit_sha256": file_sha(audit), "jobs": jobs,
        "original_planned_ticks": load_json(cohort)["original_hmb_totals"]["planned_ticks"],
        "eligible": expected,
    })


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
