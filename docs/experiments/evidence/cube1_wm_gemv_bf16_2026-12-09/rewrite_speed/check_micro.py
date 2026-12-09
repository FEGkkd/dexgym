"""Evaluate the isolated fixed-batch GEMV rewrite speed gate."""

import json
from pathlib import Path
import sys

from attribute import GEMV, read_trace


def mode(root):
    measurements = json.loads((root / "microbenchmark.json").read_text())
    assert len(measurements["raw_ms"]) == 200
    kernels = read_trace(root / "captured.json")["kernels"]
    gemvs = [row for row in kernels if GEMV.search(row["name"])]
    return dict(mean_update_ms=measurements["stats_ms"]["captured_graph"]["mean"],
                p95_update_ms=measurements["stats_ms"]["captured_graph"]["p95"],
                cuda_active_peak_mib=measurements["peak_active_mib"],
                gemv_count=len(gemvs), gemv_ms=sum(row["dur"] for row in gemvs) / 1000.)


def main():
    baseline, candidate, output = map(Path, sys.argv[1:])
    a, b = mode(baseline), mode(candidate)
    gain = (a["mean_update_ms"] - b["mean_update_ms"]) / a["mean_update_ms"]
    reduction = (a["gemv_ms"] - b["gemv_ms"]) / a["gemv_ms"]
    gates = dict(gemv_reduction=reduction >= .70, update_seconds=b["mean_update_ms"] <= 24.0)
    result = dict(baseline=a, candidate=b, update_fraction_faster=gain, gemv_fraction_reduced=reduction,
                  gates=gates, accepted=all(gates.values()), below_ten_percent=gain < .10)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["accepted"] else 10 if result["below_ten_percent"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
