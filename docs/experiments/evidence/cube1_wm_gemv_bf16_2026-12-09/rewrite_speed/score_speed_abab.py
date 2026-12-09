"""Score the staged per-update optimization against matched locked baselines."""

import importlib.util
from pathlib import Path
import json
from statistics import mean
import sys


def main():
    root, kind, scorer = sys.argv[1:]
    output = Path(root)
    spec = importlib.util.spec_from_file_location("legacy_score_abab", scorer)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    rows = {key: old.load_leg(output, key) for key in old.LEGS}
    fields = ("iteration_seconds", "wm_seconds")
    drift = {key: {metric: old.drift(rows[key+"1"], rows[key+"2"], metric) for metric in fields}
             for key in "AB"}
    means = {mode: {metric: mean(rows[mode+leg][metric]["mean"] for leg in ("1","2"))
                    for metric in fields} for mode in "AB"}
    elapsed = means["A"]["iteration_seconds"]
    reduction = (elapsed - means["B"]["iteration_seconds"]) / elapsed
    wm_reduction = means["A"]["wm_seconds"] - means["B"]["wm_seconds"]
    memory = {mode: max(rows[mode+leg]["peak_process_mib"] for leg in ("1","2")) for mode in "AB"}
    added_bytes = (memory["B"] - memory["A"]) * 1024 ** 2
    gates = dict(exclusive=all(leg["fair"] for leg in rows.values()),
                 stable=max(delta for mode in drift.values() for delta in mode.values()) <= .05,
                 iteration_reduction=reduction >= (.10 if kind == "rewrite" else .08))
    if kind == "rewrite":
        gates.update(wm_reduction=wm_reduction >= .06, memory=added_bytes <= 500_000_000)
    result = dict(kind=kind, arms=rows, same_mode_relative_drift=drift, mode_means=means,
                  iteration_fraction_faster=reduction, wm_seconds_saved=wm_reduction,
                  max_peak_process_mib=memory, memory_increase_bytes=added_bytes,
                  gates=gates, passed=all(gates.values()))
    (output / "speed_gate.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in result if key != "arms"}, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
