"""Replay frozen S1-D@R8 on the saved L4 dev jobs, or compare two dev JSON files.

Cloud staging directory (place this file next to cloud_l4.sh, use absolute paths)

    source ./cloud_l4.sh
    RUN="$L4_DIR/runs/L4_D_s1000"
    cp "$S/r0_dev.py" "$L4_DIR/r0_dev.py"
    sed 's/|l4_probe.py|/|r0_dev.py|l4_probe.py|/' "$L" > "$L4_DIR/run_r0_dev.sh"
    bash "$L4_DIR/run_r0_dev.sh" r0_dev.py --run "$RUN" --out "$S/r8.dev.json"

Offline (standard library only, reads dev_jobs.json and the two dev files)

    python3 r0_dev.py --run "$RUN" --compare r8.dev.json --out paired.json
    python3 r0_dev.py --run "$RUN" --compare r8.dev.json r00.dev.json --out paired.json

All changes are R0 minus frozen R8. final_ok refers to the last executed step,
even for an early stop. complete_final_ok also requires completing the case.
"""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(jobs):
    data = json.dumps(jobs, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def by_id(rows):
    index = {r["id"]: r for r in rows}
    if not index or len(index) != len(rows):
        raise ValueError("empty case list or duplicate id")
    return index


def evaluate(run, jobs):
    # Keep simulation and CUDA imports out of the comparison path.
    import torch
    from l4_common import load_r8
    from l4_cpu import Pool, StudentRunner
    from l4_dagger import dev_score, grouped, spec
    from projector import D435

    config = read(run / "config.json")
    params = config["params"]
    if spec(argparse.Namespace(**params)) != config:
        raise ValueError("L4 source, camera, weights or configuration differ from run")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    torch.manual_seed(params["seed"])
    student, ck = load_r8("cuda")
    student.requires_grad_(False)
    sensor = D435().cuda().eval()
    pool = Pool(params["workers"], params["K"])
    try:
        runner = StudentRunner(student.eval(), pool.W * pool.K, jobs=jobs, sensor=sensor)
        cases = pool.run(jobs, lambda entries: runner(entries, pool.K))[0]
    finally:
        pool.close()
    if any(not torch.equal(v, ck["state"][k]) for k, v in student.state_dict().items()):
        raise RuntimeError("R8 state changed during evaluation")
    summary = dict(student=config["student"], init_sha256=config["init_sha256"],
                   friction=config["friction"], workers=pool.W, K=pool.K,
                   dev=dev_score(cases), dev_by_profile=grouped(jobs, cases))
    return dict(summary=summary, cases=cases, dev_jobs_sha256=digest(jobs),
                camera_by_id={str(j["id"]): j["camera"] for j in jobs})


def checked_cases(data, jobs):
    cases = by_id(data["cases"])
    if cases.keys() != jobs.keys():
        raise ValueError(f"unpaired ids: {cases.keys() ^ jobs.keys()}")
    for i, c in cases.items():
        job = jobs[i]
        planned = job["camera"]["steps"]
        if (c["group"] != job["group"] or c["frame"] != job["frame"]
                or c["beta"] != 0 or c["teacher_frac"] or c["mode"] != "live"
                or not 0 <= c["ok"] <= c["steps"] <= planned
                or (c["complete"] and c["steps"] != planned)):
            raise ValueError(f"inconsistent dev case {i}")
    score = data["summary"]["dev"]
    if (score["cases"] != len(cases) or
            any(score[k] != sum(c[k] for c in cases.values()) for k in ("ok", "complete"))):
        raise ValueError("dev score disagrees with cases")
    for profile, counts in data["summary"]["dev_by_profile"].items():
        rows = [cases[i] for i, j in jobs.items() if j["camera"]["profile"] == profile]
        if counts != dict(segments=len(rows), live_steps=sum(c["steps"] for c in rows),
                          complete=sum(c["complete"] for c in rows)):
            raise ValueError(f"saved profile counts disagree for {profile}")
    return cases


def totals(rows, side):
    cases = [r[side] for r in rows]
    planned = sum(r["planned_steps"] for r in rows)
    steps = sum(c["steps"] for c in cases)
    ok = sum(c["ok"] for c in cases)
    return dict(cases=len(cases), complete=sum(c["complete"] for c in cases),
                final_ok=sum(c["final_ok"] for c in cases),
                complete_final_ok=sum(c["complete"] and c["final_ok"] for c in cases),
                ok=ok, steps=steps, planned_steps=planned, ok_per_planned=ok / planned,
                ok_per_executed=ok / steps if steps else None, steps_per_planned=steps / planned)


def aggregate(rows):
    transitions = {name: [] for name in ("both", "gained", "lost", "neither")}
    for row in rows:
        transitions[row["completion"]].append(row["id"])
    return dict(r8=totals(rows, "r8"), r0=totals(rows, "r0"), completion_ids=transitions,
                delta_ok=sum(r["delta_ok"] for r in rows), delta_steps=sum(r["delta_steps"] for r in rows))


def compare(jobs, baseline, trained):
    if baseline["dev_jobs_sha256"] != digest(jobs) or trained["summary"]["round"] != 0:
        raise ValueError("expected frozen replay on these dev jobs and official R0")
    index = by_id(jobs)
    before = checked_cases(baseline, index)
    after = checked_cases(trained, index)
    rows = []
    fields = ("complete", "final_ok", "steps", "ok", "reason", "end_frame", "pos_rms", "rot_rms")
    for i, j in index.items():
        a, b = before[i], after[i]
        transition = ("both" if b["complete"] else "lost") if a["complete"] else (
            "gained" if b["complete"] else "neither")
        rows.append(dict(id=i, group=j["group"], frame=j["frame"], profile=j["camera"]["profile"],
                         planned_steps=j["camera"]["steps"], completion=transition,
                         r8={k: a[k] for k in fields}, r0={k: b[k] for k in fields},
                         delta_ok=b["ok"] - a["ok"], delta_steps=b["steps"] - a["steps"]))

    def split(key):
        return {v: aggregate([r for r in rows if r[key] == v]) for v in dict.fromkeys(r[key] for r in rows)}

    return dict(dev_jobs_sha256=digest(jobs), r8_score=baseline["summary"]["dev"],
                r0_score=trained["summary"]["dev"], overall=aggregate(rows),
                by_profile=split("profile"), by_group=split("group"),
                nominal=next(r for r in rows if r["group"] == "nominal"), cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--run", required=True, type=Path, help="original L4 run directory (read only)")
    parser.add_argument("--out", required=True, type=Path, help="new JSON file outside the run directory")
    parser.add_argument("--compare", nargs="+", type=Path, metavar="JSON",
                        help="offline only: frozen replay and optional R0 (default RUN/rounds/r00.dev.json)")
    args = parser.parse_args()
    run, out = args.run.expanduser().resolve(), args.out.expanduser().resolve()
    if out.is_relative_to(run) or out.exists() or args.out.is_symlink():
        parser.error("--out must be a new file outside --run")
    if args.compare and len(args.compare) > 2:
        parser.error("use --compare R8_JSON [R0_JSON]")
    jobs = read(run / "dev_jobs.json")
    index = by_id(jobs)
    if sum(j["group"] == "nominal" for j in jobs) != 1:
        raise ValueError("expected one nominal case")
    for j in jobs:
        if (j["domain"][0] != 1 or j["beta"] != 0 or j["record"] or j["truncate"]
                or j.get("mode", "live") != "live" or j["camera"]["warm"] != 0):
            raise ValueError(f"not an L4 dev job: {j['id']}")
    if args.compare:
        r0 = args.compare[1] if len(args.compare) == 2 else run / "rounds/r00.dev.json"
        result = compare(jobs, read(args.compare[0]), read(r0))
        summary = result["overall"]
    else:
        result = evaluate(run, jobs)
        checked_cases(result, index)
        summary = result["summary"]
    payload = json.dumps(result, indent=2, allow_nan=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as fp:
        fp.write(payload + "\n")
    print(out, json.dumps(summary))


if __name__ == "__main__":
    main()
