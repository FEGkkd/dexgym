"""Summarize named CUDA kernel families in the one-update Kineto trace."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys


def family(name):
    name = name.lower()
    if re.search(r"gemv|matrix_vector", name):
        return "gemv_named"
    if re.search(r"gemm|matmul|xmma", name):
        return "gemm_named"
    return "other"


def main():
    folder = Path(sys.argv[1])
    assert (folder / "trace_exit.txt").read_text().strip() == "trace_exit=0"
    resources = [json.loads(line) for line in (folder / "trace.gpu.jsonl").read_text().splitlines()]
    assert all(not row.get("foreign") and not row.get("foreign_cpu") for row in resources)
    assert sum(row["event"] == "finished" and row["exit_code"] == 0 for row in resources) == 1
    trace = (folder / "wm_update_kernels.json").read_bytes()
    kernels = [event for event in json.loads(trace)["traceEvents"] if event.get("cat") == "kernel"]
    durations = defaultdict(float)
    families = defaultdict(float)
    counts = Counter()
    for event in kernels:
        name = event["name"]
        ms = event["dur"] / 1000
        category = family(name)
        durations[name] += ms
        families[category] += ms
        counts[category] += 1
    assert kernels and all(families[key] > 0 for key in ("gemv_named", "gemm_named", "other"))
    total = sum(families.values())
    result = dict(
        source_trace_sha256=hashlib.sha256(trace).hexdigest(),
        iterations={"from": 22000, "captured_update_iteration": 22012, "to": 22014},
        profiled_updates=1, kernel_count=len(kernels), total_named_kernel_ms=total,
        families={key: dict(count=counts[key], sum_ms=ms, share=ms / total)
                  for key, ms in sorted(families.items())},
        top_kernels=[dict(name=name, sum_ms=ms, family=family(name))
                     for name, ms in sorted(durations.items(), key=lambda row: -row[1])[:12]],
        total_matmul_family_share=(families["gemm_named"] + families["gemv_named"]) / total,
    )
    (folder / "kernel_family_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("kernel_count", "total_named_kernel_ms", "families",
                                                 "total_matmul_family_share")}, indent=2))


if __name__ == "__main__":
    main()
