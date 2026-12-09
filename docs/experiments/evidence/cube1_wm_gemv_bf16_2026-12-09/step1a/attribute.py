"""Correlate real Kineto CUDA matrix-vector launches with compiled source positions."""

from bisect import bisect_right
from collections import Counter, defaultdict
import json
from mmap import ACCESS_READ, mmap
from pathlib import Path
import re
import sys

GEMV = re.compile(r"gemv|matrix_vector", re.I)
MARKERS = ("wm_compiled_site|", "wm_eager_site|", "wm_phase_")
ATEN = {"aten::bmm", "aten::matmul", "aten::mm", "aten::einsum", "aten::addmm",
        "aten::addmv", "aten::mv"}


def events(path):
    """Read Kineto Chrome trace without retaining its full CPU stack payload."""
    with path.open("rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as body:
        offset = body.find(b'"traceEvents"')
        assert offset != -1, path
        offset = body.find(b"[", offset) + 1
        while offset < len(body):
            start = body.find(b"\n  {", offset)
            end_of_events = body.find(b"\n  ]", offset, offset + 1024)
            if start == -1 or 0 <= end_of_events < start:
                break
            stop = body.find(b"\n  }", start + 4)
            if stop == -1:
                raise ValueError(f"Truncated Kineto event in {path}")
            boundary = stop + 4
            chunk = body[start:boundary]
            keys = (b'"kernel"', b'"cuda_runtime"', b'"cuda_driver"', b'"wm_compiled_site',
                    b'"wm_eager_site', b'"wm_phase_', b'"aten::bmm"', b'"aten::einsum"',
                    b'"aten::matmul"', b'"aten::mm"', b'"aten::mv"', b'"aten::addmv"',
                    b'"aten::addmm"', b'"autograd::engine::evaluate_function: BmmBackward')
            if any(key in chunk[:512] for key in keys):
                yield json.loads(chunk)
            offset = boundary


def ranges(records):
    index = defaultdict(list)
    for row in records:
        index[row.get("tid")].append(row)
    for track in index.values():
        track.sort(key=lambda row: row["ts"])
    return index


def enclosing(index, tid, timestamp, lookback=15):
    track = index.get(tid, ())
    if not track:
        return None
    pos = bisect_right(track, timestamp, key=lambda row: row["ts"])
    for row in reversed(track[max(0, pos - lookback):pos]):
        if timestamp <= row["ts"] + row["dur"]:
            return row
    return None


def read_trace(path):
    kernels, launches, marker, phases, operators, backward = [], {}, [], [], {}, []
    for event in events(path):
        if event.get("ph") != "X":
            continue
        kind, name = event.get("cat"), event.get("name", "")
        args = event.get("args", {})
        event.pop("args", None)
        if kind == "kernel":
            event["launch"] = {key: args.get(key) for key in
                               ("correlation", "grid", "block", "External id",
                                "registers per thread", "shared memory", "graph node id", "stream")}
            kernels.append(event)
        elif kind in ("cuda_runtime", "cuda_driver") and "correlation" in args:
            event["external_id"] = args.get("External id")
            launches[args["correlation"]] = event
        elif kind in ("cpu_op", "user_annotation"):
            if name.startswith(MARKERS[:2]):
                marker.append(event)
            elif name.startswith(MARKERS[2]):
                phases.append(event)
            elif name in ATEN and "External id" in args:
                event["shape"] = args.get("Input Dims")
                event["sequence"] = args.get("Sequence number")
                event["stack"] = args.get("Call stack", "")
                operators[args["External id"]] = event
            elif name.startswith("autograd::engine::evaluate_function: BmmBackward"):
                event["sequence"] = args.get("Sequence number")
                backward.append(event)
    ordered = sorted(kernels, key=lambda row: row["ts"])
    return dict(kernels=ordered, launches=launches, marker=ranges(marker), phases=phases,
                operators=operators, backward=ranges(backward))


def signature(row):
    launch = row["launch"]
    return (row["name"], tuple(launch["grid"] or ()), tuple(launch["block"] or ()),
            launch["registers per thread"], launch["shared memory"])


def locate(kernel, trace):
    runtime = trace["launches"].get(kernel["launch"]["correlation"])
    if runtime is None:
        return None, None
    tag = enclosing(trace["marker"], runtime["tid"], runtime["ts"])
    phase = next((row["name"].removeprefix("wm_phase_") for row in trace["phases"]
                  if row["ts"] <= runtime["ts"] <= row["ts"] + row["dur"]), None)
    return tag, phase


def digest(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(folder):
    files = {}
    pattern = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*[:=].*?= torch\.ops\.aten\.(\w+)\.")
    for code in folder.rglob("output_code.py"):
        lines = code.read_text().splitlines()
        fx = code.with_name("fx_graph_readable.py")
        parents = {}
        source = None
        for row in fx.read_text().splitlines():
            if row.lstrip().startswith("# File:"):
                source = row.strip().split("/supermimic/", 1)[-1].split(", code:", 1)[0]
            node = pattern.match(row)
            if node and source is not None:
                parents[node[1]] = (node[2], source)
        mapping_path = code.with_name("inductor_provenance_tracking_node_mappings.json")
        mappings = json.loads(mapping_path.read_text()) if mapping_path.exists() else {}
        files[digest(code)] = (lines, parents, mappings, code.parent.name)
    return files


def kernel_stacks(folder):
    stacks = []
    for path in sorted((folder / "torch_trace").glob("*.log")):
        with path.open() as stream:
            for line in stream:
                if '"name": "inductor_provenance_tracking_kernel_stack_traces"' in line:
                    stacks.append(json.loads(next(stream).strip()))
    assert len(stacks) == 2, "Expected one AOT forward and one backward stack artifact"
    return dict(zip(("forward", "backward"), stacks, strict=True))


def application_frames(stack):
    return tuple(f"{path}:{line} in {function}" for path, line, function in re.findall(
        r'File "[^"]+/supermimic/([^"]+)", line ([0-9]+), in ([^\n]+)', stack
    ))


def compiled_join(annotated, graph, folder):
    calls = [k for k in annotated["kernels"] if GEMV.search(k["name"])]
    captured = [k for k in graph["kernels"] if GEMV.search(k["name"])]
    assert len(captured) and len({k["launch"]["stream"] for k in captured}) == 1
    assert len({k["launch"]["stream"] for k in calls}) == 1
    assert list(map(signature, calls)) == list(map(signature, captured)), "named GEMV order changed"
    markers = json.loads((folder / "compiled_sites.json").read_text())
    files = provenance(folder / "inductor_debug")
    stacks = kernel_stacks(folder)
    modules = {}
    for path in {row["file"] for row in markers.values()}:
        modules[path] = files[digest(Path(path))]

    results = []
    for eager_launch, graph_launch in zip(calls, captured, strict=True):
        row = dict(duration_us=graph_launch["dur"], compiled_duration_us=eager_launch["dur"],
                   kernel=graph_launch["name"], signature=signature(graph_launch))
        tag, phase = locate(eager_launch, annotated)
        if (not tag or tag["name"] not in markers or phase not in {"forward", "backward"}):
            results.append(row | {"unattributed": "missing call marker or phase"})
            continue
        site = markers[tag["name"]]
        lines, sources, maps, phase_name = modules[site["file"]]
        assert phase in phase_name
        num = site["line"]
        if lines[num - 1].strip() != site["source"]:
            raise ValueError("Debug code and executable call site differ")
        handle = lines[num - 2].split("[Provenance debug handles]", 1)[-1].strip()
        frames = sorted({app for value in stacks[phase].get(handle, [])
                         if (app := application_frames(value))})
        leaves = {trace[-1] for trace in frames}
        operator = tag["name"].split("|")[1]
        options = [sources[node] for node in maps.get("cppCodeToPost", {}).get(handle, [])
                   if node in sources and sources[node][0] == operator]
        if len(leaves) != 1 or (options and next(iter(leaves)) not in {value[1] for value in options}):
            results.append(row | {"unattributed": "ambiguous operator provenance", "handle": handle,
                                  "choices": sorted(leaves), "phase": phase})
            continue
        source = next(iter(leaves))
        results.append(row | dict(phase=phase, operator=operator, source=source, handle=handle,
                                  parent_frames=sorted({trace[-2] for trace in frames if len(trace) > 1}),
                                  shape=tag["name"].rsplit("|", 1)[-1], generated_line=num))
    return results


def eager_details(trace):
    accum = defaultdict(lambda: {"calls": 0, "ms": 0.0})
    forward_by_sequence = {}
    for row in trace["operators"].values():
        tag = enclosing(trace["marker"], row["tid"], row["ts"])
        if row.get("sequence") is not None and tag is not None:
            forward_by_sequence[row["sequence"]] = tag

    for kernel in trace["kernels"]:
        if not GEMV.search(kernel["name"]):
            continue
        tag, phase = locate(kernel, trace)
        runtime = trace["launches"].get(kernel["launch"]["correlation"])
        if tag is None and runtime is not None:
            parent = enclosing(trace["backward"], runtime["tid"], runtime["ts"])
            if parent is not None:
                tag = forward_by_sequence.get(parent["sequence"])
                phase = "backward"
        operator = trace["operators"].get(kernel["launch"].get("External id"))
        source = tag["name"].split("|")[2].split("/supermimic/", 1)[-1] if tag else "unattributed"
        shape = str(operator["shape"]) if operator and operator["shape"] else (tag["name"].rsplit("|", 1)[-1] if tag else None)
        group = accum[(source, phase, shape)]
        group["calls"] += 1
        group["ms"] += kernel["dur"] / 1000
    return [dict(source=source, phase=phase, shape=shape, **v)
            for (source, phase, shape), v in sorted(accum.items(), key=lambda pair: -pair[1]["ms"])]


def summarize(results):
    origins = defaultdict(lambda: {"calls": 0, "forward_ms": 0., "backward_ms": 0., "compiled_ms": 0.})
    total = sum(row["duration_us"] for row in results) / 1000
    for row in results:
        if "source" in row:
            group = origins[(row["source"], row["operator"], row["shape"])]
            group[row["phase"] + "_ms"] += row["duration_us"] / 1000
            group["compiled_ms"] += row["compiled_duration_us"] / 1000
            group["calls"] += 1
    sites = [dict(source=source, operator=operator, shape=shape, **values,
                  share=(values["forward_ms"] + values["backward_ms"]) / total)
             for (source, operator, shape), values in origins.items()]
    sites.sort(key=lambda row: -row["share"])
    return dict(total_gemv_ms=total, gemv_kernels=len(results), covered_share=sum(x["share"] for x in sites),
                source_sites=sites,
                unattributed_reasons=dict(Counter(row["unattributed"] for row in results if "unattributed" in row)))


def main():
    folder = Path(sys.argv[1])
    assert (folder / "exit.txt").read_text().strip() == "trace_exit=0"
    monitored = [json.loads(line) for line in (folder / "resource.jsonl").read_text().splitlines()]
    assert all(not row.get("foreign") and not row.get("foreign_cpu") for row in monitored)
    assert sum(row["event"] == "finished" and row["exit_code"] == 0 for row in monitored) == 1
    compiled, captured = (read_trace(folder / f"{name}.json") for name in ("compiled", "captured"))
    results = compiled_join(compiled, captured, folder)
    summary = summarize(results)
    summary["method"] = "CUDA launch and callsite in compiled trace, matching entire single-stream GEMV signature order in replay, and Inductor extern provenance"
    (folder / "gemv_attribution_by_kernel.json").write_text(json.dumps(results, indent=2))
    (folder / "gemv_attribution.json").write_text(json.dumps(summary, indent=2))
    print("graph GEMV time, count, coverage", summary["total_gemv_ms"], summary["gemv_kernels"], summary["covered_share"])
    print("unattributed", summary["unattributed_reasons"])
    for row in summary["source_sites"][:14]:
        print(row)
    if not (folder / "eager_details.json").is_file():
        detail = eager_details(read_trace(folder / "eager.json"))
        (folder / "eager_details.json").write_text(json.dumps(detail, indent=2))
    return 0 if summary["covered_share"] >= .90 else 2


if __name__ == "__main__":
    raise SystemExit(main())
