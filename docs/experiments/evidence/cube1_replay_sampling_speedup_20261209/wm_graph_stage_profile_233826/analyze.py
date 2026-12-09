"""Validate matched Cube1 profiling legs and summarize the timing partitions."""

from datetime import datetime
import json
import math
from pathlib import Path
from statistics import mean, median, quantiles
import sys

FIRST, LAST = 22051, 22120
STAGES = ("forward_and_loss", "backward", "clip_and_check", "adam")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def stats(values):
    values = list(values)
    if len(values) < 2 or any(not math.isfinite(v) for v in values):
        raise ValueError("Missing or nonfinite data")
    return dict(mean=mean(values), p50=median(values),
                p95=quantiles(values, n=100, method="inclusive")[94], maximum=max(values))


def resource_window(folder, arm, start, end):
    def epoch(row):
        return datetime.fromisoformat(row["utc"]).timestamp()

    events = read_rows(folder / f"{arm}.gpu.jsonl")
    launched = [row for row in events if row["event"] == "started"]
    finished = [row for row in events if row["event"] == "finished"]
    telemetry = [row for row in events if row["event"] == "device_sample"]
    assert len(launched) == len(finished) == 1 and finished[0]["exit_code"] == 0
    assert not launched[0]["foreign"] and not launched[0]["foreign_cpu"]
    assert all(not row["foreign"] and not row["foreign_cpu"] for row in telemetry)
    before = [epoch(row) for row in telemetry if epoch(row) <= start]
    window = [row for row in telemetry if start <= epoch(row) <= end]
    after = [epoch(row) for row in telemetry if epoch(row) >= end]
    assert before and window and after, arm
    times = [before[-1], *(epoch(row) for row in window), after[0]]
    gap = max(next_time - time for time, next_time in zip(times[:-1], times[1:], strict=True))
    assert gap <= 9, (arm, gap)
    return dict(telemetry_samples=len(window), max_gap_s=gap,
                peak_gpu_memory_mib=finished[0]["peak_own_memory_mib"],
                cpu_load1=stats(row["cpu_load1"] for row in window))


def load_arm(folder, arm):
    rows = read_rows(folder / arm / "training_metrics.jsonl")
    window = [r for r in rows if FIRST <= r["iteration"] <= LAST]
    assert [r["iteration"] for r in window] == list(range(FIRST, LAST + 1))
    assert all(r["wm_breakdown"]["updates"] == 10 for r in window)
    start = window[0]["wm_breakdown_wall_unix_s"] - window[0]["wm_seconds"]
    end = window[-1]["wm_breakdown_wall_unix_s"]
    result = dict(
        measured_iterations=len(window),
        wm_updates=sum(r["wm_breakdown"]["updates"] for r in window),
        isolation=resource_window(folder, arm, start, end),
        wm_loss=stats(r["world_model"]["wm_loss"] for r in window),
        update_wall_seconds=stats(r["wm_breakdown"]["update_seconds"] for r in window),
        update_cuda_seconds=stats(r["wm_breakdown"]["cuda_event_seconds"]["update"] for r in window),
        **{name: stats(r[name] for r in window) for name in ("iteration_seconds", "wm_seconds")},
    )
    if arm == "measured":
        samples = [r["wm_breakdown"]["graph_stages_ms"] for r in window]
        for sample in samples:
            assert all(sample[key] > 0 for key in (*STAGES, "captured_graph"))
            assert abs(sum(sample[key] for key in STAGES) - sample["captured_graph"]) <= 0.02
            assert sample["outer_update_cuda"] >= sample["captured_graph"], sample
        result["graph_gpu_ms"] = {key: stats(row[key] for row in samples) for key in samples[0]}
        result["graph_gpu_ms"]["outer_minus_graph"] = stats(
            row["outer_update_cuda"] - row["captured_graph"] for row in samples
        )
        graph_ms = result["graph_gpu_ms"]["captured_graph"]["mean"]
        result["graph_gpu_share"] = {key: result["graph_gpu_ms"][key]["mean"] / graph_ms
                                     for key in STAGES}
        result["sampled_graph_updates"] = len(samples)
    return result


def main():
    root = Path(sys.argv[1])
    arms = {arm: load_arm(root, arm) for arm in ("baseline", "measured")}
    relative = {}
    for name in ("iteration_seconds", "wm_seconds", "update_wall_seconds", "update_cuda_seconds"):
        base, probe = (arms[arm][name]["mean"] for arm in arms)
        relative[name] = (probe - base) / base
    report = dict(
        count_first_of_each_wm_iteration=True,
        range_inclusive=(FIRST, LAST),
        arms=arms,
        relative_probe_vs_baseline=relative,
        timing_perturbation_within_five_percent=all(abs(value) <= .05 for value in relative.values()),
    )
    (root / "graph_stage_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {"relative_probe_vs_baseline": relative,
               "timing_perturbation_within_five_percent": report["timing_perturbation_within_five_percent"],
               "graph_gpu_ms": arms["measured"]["graph_gpu_ms"], "gpu_share": arms["measured"]["graph_gpu_share"]}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
