"""Score the cold-launch, unshared ABAB replay breakdown measurement."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np

PHASES = ("cpu_index_seconds", "cpu_gather_mask_seconds", "pin_h2d_seconds", "update_seconds")
LEGS = ("A1", "B1", "A2", "B2")
FIRST, LAST = 22100, 22300

def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]

def summary(values):
    data = np.asarray(values, dtype=np.float64)
    if not len(data) or not np.isfinite(data).all():
        raise ValueError("Missing or nonfinite measurements")
    return dict(mean=float(data.mean()), p50=float(np.median(data)),
                p95=float(np.quantile(data, .95)), maximum=float(data.max()))

def epoch(row):
    return datetime.fromisoformat(row["utc"]).timestamp()

def load_leg(root, name):
    path = root / name
    ledger = [row for row in rows(path / "training_metrics.jsonl") if FIRST <= row["iteration"] <= LAST]
    if [row["iteration"] for row in ledger] != list(range(FIRST, LAST + 1)):
        raise ValueError(f"{name} does not have 201 uniquely measured updates")
    instrumentation = [row["wm_breakdown"] for row in ledger]
    if any(row["updates"] != 10 for row in instrumentation):
        raise ValueError(f"{name} does not have 10 measured WM updates per iteration")
    start, end = (ledger[0]["wm_breakdown_wall_unix_s"] - ledger[0]["wm_seconds"],
                  ledger[-1]["wm_breakdown_wall_unix_s"])
    events = rows(root / f"{name}.gpu.jsonl")
    launched = [row for row in events if row["event"] == "started"]
    completed = [row for row in events if row["event"] == "finished"]
    if len(launched) != 1 or len(completed) != 1 or completed[0]["exit_code"] != 0:
        raise ValueError(f"{name} did not run under the guard exactly once")
    telemetry = [row for row in events if row["event"] == "device_sample"]
    measured_gpu = [row for row in telemetry if start <= epoch(row) <= end]
    before = [epoch(row) for row in telemetry if epoch(row) <= start]
    after = [epoch(row) for row in telemetry if epoch(row) >= end]
    if not measured_gpu or not before or not after:
        raise ValueError(f"{name} has no telemetry bracketing the measured interval")
    intervals = [before[-1], *(epoch(row) for row in measured_gpu), after[0]]
    monitor_gap = max(np.diff(intervals))
    cpu = summary([row["cpu_load1"] for row in measured_gpu])
    fair = (monitor_gap <= 9.0 and not launched[0]["foreign"] and not launched[0]["foreign_cpu"]
            and all(not row["foreign"] and not row["foreign_cpu"] for row in measured_gpu))
    out = {key: summary([r[key] for r in ledger]) for key in ("iteration_seconds", "wm_seconds", "collection_seconds")}
    out["phase_seconds"] = phases = {key: summary([r[key] for r in instrumentation]) for key in PHASES}
    if any(r[k] < 0 for r in instrumentation for k in PHASES):
        raise ValueError(f"{name} has negative timing data")
    out["wm_loss"] = summary([row["world_model"]["wm_loss"] for row in ledger])
    out["cuda_event_seconds"] = {key: summary([r["cuda_event_seconds"][key] for r in instrumentation])
                                 for key in ("pin_h2d", "update")}
    exclusive_total = sum(item["mean"] for item in phases.values())
    out.update(
        n=len(ledger), wm_fits=sum(row["updates"] for row in instrumentation),
        unaccounted_fraction=(out["wm_seconds"]["mean"] - exclusive_total) / out["wm_seconds"]["mean"],
        gather_transfer_fraction=(phases[PHASES[1]]["mean"]+phases[PHASES[2]]["mean"])/out["wm_seconds"]["mean"],
        preflight_cpu_load1=launched[0]["cpu_load1"], measured_cpu_load1=cpu,
        measured_gpu_utilization=summary([row["utilization"] for row in measured_gpu]),
        peak_process_mib=completed[0]["peak_own_memory_mib"], measured_telemetry_count=len(measured_gpu),
        max_telemetry_gap_seconds=float(monitor_gap), fair=fair)
    return out

def drift(first, second, metric):
    a, b = first[metric]["mean"], second[metric]["mean"]
    return abs(a-b)/((a+b)/2)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    results = {name: load_leg(args.root, name) for name in LEGS}
    stability = {mode: {metric: drift(results[mode+"1"], results[mode+"2"], metric)
                       for metric in ("iteration_seconds", "wm_seconds")} for mode in ("A", "B")}
    graph_share = ((results["B1"]["gather_transfer_fraction"]*results["B1"]["wm_seconds"]["mean"]
                   + results["B2"]["gather_transfer_fraction"]*results["B2"]["wm_seconds"]["mean"])
                   / (results["B1"]["wm_seconds"]["mean"]+results["B2"]["wm_seconds"]["mean"]))
    checks = dict(
        exclusive=all(x["fair"] for x in results.values()),
        stable=all(value <= .05 for mode in stability.values() for value in mode.values()),
        phase_coverage=all(abs(x["unaccounted_fraction"]) <= .05 for x in results.values()),
        graph_replay_share=graph_share >= .40,
    )
    code = (0 if all(checks.values()) else 3 if not (checks["exclusive"] and checks["stable"]) else 2)
    evidence = dict(isolation="foreign_training_evaluation_or_gpu_compute", order=LEGS, intervals=[FIRST,LAST], arms=results, same_mode_relative_drift=stability,
                    graph_pooled_gather_transfer_share=graph_share, gates=checks, exit_code=code)
    (args.root / "step1_gate.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    return code

if __name__ == "__main__":
    raise SystemExit(main())
