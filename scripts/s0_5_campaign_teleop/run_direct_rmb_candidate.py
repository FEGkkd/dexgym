#!/usr/bin/env python3
"""Run isolated candidate construction and sampled physics with per-root failure receipts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import write_json


ROOT5 = "capture:b63bc72d2e8b2ee395e966f6"
SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
DOCS = REPO / "docs/s0-5"


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def identity(args):
    paths = {name: getattr(args, name) for name in (
        "cohort", "hmb_manifest", "model", "model_receipt", "frames", "bridge", "marvin_config", "wuji", "wuji_bridge")}
    files = ("build_causal_native_rmb.py", "screen_causal_rmb_physics.py", "parity_manus_events.py")
    for name in files:
        paths[name] = SCRIPTS / name
    task = REPO / "source/dexgym/tasks/direct/wholebody_s05/v1"
    for file in (task / "rmb/human_motion_features.py", task / "task/physics.py"):
        paths[file.name] = file
    return {key: sha(file) for key, file in paths.items()}


def run_root(args, source, frozen_identity):
    root = source["root"]
    key = root.removeprefix("capture:")
    if len(key) != 24 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Unrecognized signed capture ID")
    base = args.out / "attempts" / key
    base.mkdir(parents=True, exist_ok=False)
    events = args.event_cache / key
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    executed = []
    start = perf_counter()

    def step(label, arguments):
        command = [sys.executable, str(SCRIPTS / arguments[0]), *map(str, arguments[1:])]
        with (base / f"{label}.log").open("x", encoding="utf-8") as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=REPO, check=False)
        executed.append({"name": label, "command": command, "pid_scope": "synchronous_child",
                         "exit": process.returncode, "log_sha256": sha(base / f"{label}.log")})
        return process.returncode == 0

    have_events = (events / "event-audit.json").is_file() and (events / "manus-events.jsonl").is_file()
    if not have_events and events.exists():
        events = base / "events"
    if not have_events:
        have_events = step("events", ["parity_manus_events.py", "--cohort", args.cohort, "--root", root,
                                     "--hmb-products", args.hmb_products, "--out", events])
    candidate, physical = base / "reference", base / "physical"
    have_reference = have_events and step("reference", [
        "build_causal_native_rmb.py", "--cohort", args.cohort, "--hmb-products", args.hmb_products,
        "--hmb-manifest", args.hmb_manifest, "--root", root, "--events", events/"manus-events.jsonl",
        "--event-audit", events/"event-audit.json", "--model", args.model, "--model-receipt", args.model_receipt,
        "--frames", args.frames, "--teleop", args.teleop, "--bridge", args.bridge, "--marvin-config", args.marvin_config,
        "--wuji", args.wuji, "--wuji-bridge", args.wuji_bridge, "--out", candidate,
    ])
    have_physical = have_reference and step("physical", [
        "screen_causal_rmb_physics.py", "--candidate", candidate/"manifest.json", "--model", args.model,
        "--model-receipt", args.model_receipt, "--out", physical,
    ])
    manifests = {}
    for path, ok in ((candidate, have_reference), (physical, have_physical)):
        if ok:
            manifest = json.loads((path/"manifest.json").read_bytes())
            if manifest["root"] != root or manifest["planned_ticks"] != source["planned_ticks"]:
                raise ValueError("Output does not match the signed source denominator")
            manifests[path.name] = {"path": str(path/"manifest.json"), "sha256": sha(path/"manifest.json"),
                                    "counts": manifest.get("physical_counts", manifest.get("row_counts")),
                                    "reasons": manifest.get("reason_counts"),
                                    "denominators": manifest.get("source_denominators", manifest.get("denominators"))}
    result = {"root": root, "split": source["split"], "planned_ticks": source["planned_ticks"],
              "partition_count": len(source["hmb_partitions"]), "manifests": manifests, "steps": executed,
              "status": "SCREENED_CANDIDATE" if have_physical else
              ("SCREEN_FAILED" if have_reference else ("REFERENCE_FAILED" if have_events else "SOURCE_FAILED")),
              "wall_seconds": perf_counter() - start, "frozen_input_sha256": frozen_identity}
    write_json(base/"receipt.json", result)
    print(result["root"], result["status"], manifests.get("physical", {}).get("counts"), flush=True)
    return result


def select(args, roots):
    explicit = set(args.root)
    if args.phase == "root5":
        explicit = {ROOT5}
    if args.phase == "pilot" and (len(explicit) < 2 or ROOT5 in explicit):
        raise ValueError("Pilot requires at least two other preregistered Train sources")
    if args.phase in ("train", "validation") and explicit:
        raise ValueError("Full split processing uses the signed cohort without selection")
    if explicit and not explicit <= {s["root"] for s in roots}:
        raise ValueError("An explicit root is outside the signed cohort")
    split = "Validation" if args.phase == "validation" else "Train"
    selected = [s for s in roots if s["split"] == split and (not explicit or s["root"] in explicit)]
    if not selected or (explicit and len(selected) != len(explicit)):
        raise ValueError("Root phase does not match the signed split")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "cohort", "event-cache", "hmb-products", "hmb-manifest", "model", "model-receipt",
                 "frames", "teleop", "bridge", "marvin-config", "wuji", "wuji-bridge"):
        parser.add_argument(f"--{name}", required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--phase", required=True, choices=("root5", "pilot", "train", "validation"))
    parser.add_argument("--root", action="append", default=[])
    parser.add_argument("--train-receipt", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    cohort = json.loads(args.cohort.read_bytes())
    if not cohort["native_assets_sha256_checked"] or cohort["selected_root_count"] != 32:
        raise ValueError("Expected all 32 byte-verified roots from signed HMB")
    selected = select(args, cohort["selected_roots"])
    frozen = identity(args)
    if args.phase == "validation":
        if args.train_receipt is None:
            raise ValueError("Validation requires the completed Train attempt receipt")
        train = json.loads(args.train_receipt.read_bytes())
        if (train["phase"] != "train" or train["frozen_input_sha256"] != frozen
                or {row["root"] for row in train["rows"]} != {s["root"] for s in cohort["selected_roots"]
                                                            if s["split"] == "Train"}):
            raise ValueError("Validation build differs from the frozen complete Train attempt")
    args.out.mkdir(parents=True, exist_ok=False)
    args.event_cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda source: run_root(args, source, frozen), selected))
    if identity(args) != frozen:
        raise RuntimeError("Candidate inputs changed while the run was active")
    write_json(args.out/"stage-receipt.json", {
        "schema": "s05.direct_rmb_stage_receipt.v1", "scope": "DIAGNOSTIC_ONLY", "phase": args.phase,
        "frozen_input_sha256": frozen, "rows": rows, "workers": args.workers,
        "planned_ticks": sum(row["planned_ticks"] for row in rows), "formal_coverage_credit": False,
    })


if __name__ == "__main__":
    main()
