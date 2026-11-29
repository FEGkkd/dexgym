#!/usr/bin/env python3
"""Render an explicit list of causal RMB roots and write a portable video index."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys


RENDERER = Path(__file__).with_name("render_causal_rmb_physics.py")
INPUTS = ("reference", "physical", "baseline_reference", "baseline_physical")
ROOT5 = "capture:b63bc72d2e8b2ee395e966f6"


def load_jobs(path):
    return resolve_jobs(path, json.loads(path.read_bytes()))


def resolve_jobs(path, jobs):
    roots = [job["root"] for job in jobs]
    if not roots or any(type(root) is not int or root < 1 for root in roots) or len(set(roots)) != len(roots):
        raise ValueError("Jobs must have unique positive integer root numbers")
    for job in jobs:
        if not job.get("reference") or not job.get("physical"):
            raise ValueError(f"Reference and physical manifests are required for root {job['root']}")
        if job.get("baseline_reference") and not job.get("baseline_physical"):
            raise ValueError(f"Baseline physical manifest is required for root {job['root']}")
        for name in INPUTS:
            if job.get(name):
                job[name] = (path.parent / job[name]).resolve(strict=True)
    return sorted(jobs, key=lambda job: job["root"])


def load_cohort(path):
    source = json.loads(path.read_bytes())
    entries = [r for key in ("Train", "Validation") for r in source["splits"][key]["roots"]]
    if len(entries) != 32 or any(r["status"] != "REPLAYED_DIAGNOSTIC_CANDIDATE" for r in entries):
        raise ValueError("Expected complete playback receipts for the frozen 32-source cohort")
    slots = iter(i for i in range(1, 33) if i != 5)
    jobs = []
    for root in entries:
        files = root["manifests"]
        primary = root["root"] == ROOT5
        job = {"root": 5 if primary else next(slots), "capture": root["root"], "split": root["split"],
               "reference": files["reference"]["path"], "physical": files["physical"]["path"],
               "baseline_physical": files["raw_zero_physical"]["path"]}
        if primary:
            job["baseline_reference"] = files["parent_reference"]["path"]
        jobs.append(job)
    return resolve_jobs(path, jobs)


def render_job(job, args, env):
    root = job["root"]
    name = f"root-{root:02d}"
    out = args.out / name
    log_path = args.out / f"{name}.log"
    full = root == 5
    label = "Root 05" if root == 5 else f"{job.get('split', 'Capture')} {root:02d}"
    command = [sys.executable, str(RENDERER), "--model", str(args.model), "--model-receipt", str(args.model_receipt),
               "--out", str(out), "--label", label, "--variant", args.variant,
               "--baseline-label", args.baseline_label, "--fps", str(job.get("fps", 12.5 if full else 6.25)),
               "--panel-width", str(job.get("panel_width", 512 if full else 384))]
    for key in INPUTS:
        if job.get(key):
            command.extend(("--" + key.replace("_", "-"), str(job[key])))
    with log_path.open("wb") as log:
        status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=False).returncode
    result = {"root": root, "status": status, "log": log_path.name, "label": label,
              "capture": job.get("capture"), "split": job.get("split")}
    if status == 0:
        receipt = json.loads((out / "receipt.json").read_bytes())
        result.update({key: receipt[key] for key in ("input_ticks", "source_duration_s", "fps", "frames",
                       "candidate_feedback_frames", "baseline_feedback_frames", "video_sha256")})
        result.update(video=f"{name}/replay.mp4", receipt=f"{name}/receipt.json", poster=f"{name}/poster.png")
    print(f"Root {root:02d} render exit {status}", flush=True)
    return result


def write_index(out, variant, results):
    index = {"scope": "DIAGNOSTIC_ONLY", "variant": variant, "roots": results}
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    lines = ["# Causal RMB MuJoCo replays", "", variant, "",
             "Each video follows the source timeline and samples recorded MuJoCo feedback.",
             "Entries other than the identified Root 05 are numbered for this playlist.", "",
             "| Root | Source ticks | Source duration | FPS | Candidate feedback frames | Output |",
             "| --- | ---: | ---: | ---: | ---: | --- |"]
    for result in results:
        root = result["root"]
        if result["status"] != 0:
            lines.append(f"| {root:02d} | — | — | — | — | [Render log]({result['log']}) |")
            continue
        lines.append(f"| {root:02d} | {result['input_ticks']:,} | {result['source_duration_s']:.2f} s | "
                     f"{result['fps']:g} | {result['candidate_feedback_frames']:,}/{result['frames']:,} | "
                     f"[Video]({result['video']}) · [Receipt]({result['receipt']}) |")
    (out / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ready = [r for r in results if not r["status"]]
    catalog = json.dumps(ready).replace("<", "\\u003c")
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>S0-5 MuJoCo 回放</title><style>
body{font:16px system-ui,sans-serif;margin:24px auto;padding:0 16px;max-width:1280px;background:#edf3f7;color:#172c3d}
video{width:100%;margin-top:12px;background:#132432}select{max-width:100%;padding:8px;color:#172c3d}
h1{font-size:25px}a{color:#175c86}p{max-width:82ch}
</style><h1>S0-5 手指微调 · MuJoCo 回放</h1>
<label for="choice">选择录制</label> <select id="choice"></select>
<p id="info"></p><video id="player" controls playsinline preload="metadata"></video>
<p><a href="index.md">完整清单与回执</a></p><script>
const entries = __CATALOG__;
const choice = document.querySelector("#choice");
const player = document.querySelector("#player");
for (const [i, item] of entries.entries()) choice.add(new Option(item.label, i));
function show() {
  const item = entries[choice.value];
  if (!item) return;
  player.src = item.video;
  player.poster = item.poster;
  document.querySelector("#info").textContent =
    [item.capture, item.split, item.source_duration_s.toFixed(2) + " 秒",
      item.fps + " FPS", "实测反馈画面 " + item.candidate_feedback_frames + "/" + item.frames].filter(Boolean).join(" · ");
}
const first = entries.findIndex(item => item.root === 5);
if (first >= 0) choice.value = first;
choice.addEventListener("change", show);
show();
</script></html>
"""
    (out / "index.html").write_text(page.replace("__CATALOG__", catalog), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        'Jobs JSON is a list of objects with root, reference, physical, and optional baseline_reference '
        'and baseline_physical fields. Manifest paths are relative to the jobs file or absolute.'))
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--jobs", type=Path)
    inputs.add_argument("--cohort", type=Path, help="Use the completed 32-root post-Wuji cohort")
    for name in ("model", "model-receipt", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--variant", default="SDK postfilter 0 mm")
    parser.add_argument("--baseline-label", default="Baseline")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    jobs = load_cohort(args.cohort) if args.cohort else load_jobs(args.jobs)
    args.out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda job: render_job(job, args, env), jobs))
    write_index(args.out, args.variant, results)
    return int(any(result["status"] for result in results))


if __name__ == "__main__":
    sys.exit(main())
