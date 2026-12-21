"""W06 load branches for the locked L4 R3 export. Native physics, no updates.

Place next to run_l4.sh in the cloud bundle. Use a separate launcher:
  sed 's/|l4_probe.py|/|accept_w06.py|l4_probe.py|/' run_l4.sh > run_w06.sh
  bash run_w06.sh accept_w06.py --checkpoint /abs/r03.student.pt --out /abs/new_dir --workers 8 --K 8
By default reconstruct the bank following Stage 1 evalfix.py. --bank accepts
an original, trusted directory with bank.json and shard.*.snaps.pkl files.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import tempfile
import time

import numpy as np

R3_SHA = "641d876b479396939d8f6cc70d43c6414572ad4a329473866465ebef2e066b06"
MODES = ("live", "freeze_obj", "freeze_cur", "teacher")
PUSH = {"none": (0., 0., 0), "lin10": (.2, 0., 10), "ang10": (0., 4., 10), "ang25": (0., 4., 25)}
WARM, HORIZON, FIRST = 32, 150, 50


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def dump(path, data):
    encoded = json.dumps(data, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as f:
        f.write(encoded)


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def read_shards(path):
    snaps = {}
    for file in sorted(path.glob("shard.*.snaps.pkl")):
        with file.open("rb") as fp:
            shard = pickle.load(fp)
        if snaps.keys() & shard.keys():
            raise ValueError("duplicate snapshot keys")
        snaps.update(shard)
    return snaps


def collect_bank(workers, out):
    import simcore as sc
    from pool import Pool
    rng = np.random.default_rng(9301)
    poses = [None]
    while len(poses) < 6:
        pose = sc.perturbed_pose(0, rng, 4., 4.)
        if pose is not None:
            poses.append([float(v) for v in pose])
    jobs = [dict(id=6_100_000 + i, kind="bankrun", beta=1., seed=9301 + i, truncate=False,
                 record=True, bank=True, kick_rate=None, frame=0, pose=p, hold=0, domain=None,
                 max_steps=954) for i, p in enumerate(poses)]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        pool = Pool(min(workers, 6), 1)
        try:
            runs, frames, sec = pool.run(jobs, None, log=log)
            pool.flush(Path(tmp) / "shard")
        finally:
            pool.close()
        snaps = read_shards(Path(tmp))
    return dict(runs=sorted(runs, key=lambda r: r["id"]), poses=poses, frames=frames, sec=sec), snaps


def bank_info(meta, snaps):
    if len(meta["runs"]) != 6:
        raise ValueError("expected six Teacher rollouts")
    keep, metrics = [], {}
    for run in meta["runs"]:
        for s in run["saved"]:
            key = tuple(s["key"])
            stash, rows = snaps[key]
            last = rows[-10:]
            if not (40 <= s["cursor"] <= 780 and len(last) == 10 and
                    all(r[9] <= 10 and r[10] <= 15 for r in last)):
                continue
            if len(rows) < WARM or rows[-1][8] != s["cursor"] or key[1] % 40:
                raise ValueError(f"unexpected bank history at {key}")
            keep.append(dict(key=list(key), cursor=s["cursor"], run=run["id"] - 6_100_000))
            metrics[key] = dict(pre_pos_mm=[float(r[9]) for r in last],
                                pre_rot_deg=[float(r[10]) for r in last],
                                physics_arrays_sha256=digest(stash[2]),
                                prefix_sha256=digest(r[k] for r in rows[-WARM:] for k in (0, 4, 5, 6)))
    keep.sort(key=lambda m: (m["run"], m["cursor"]))
    if not keep or len(keep) != len(metrics) or meta.get("keep", keep) != keep:
        raise ValueError("bank selection differs from original keep list")
    return dict(meta, keep=keep, expected_count=104, count_matches=len(keep) == 104,
                checks=[metrics[tuple(m["key"])] for m in keep])


def branches(keep, snaps):
    from l4_common import attach, clock_for
    jobs, plan = [], []
    for i, m in enumerate(keep):
        v, w = np.random.default_rng(9401 + i).normal(size=(2, 3))
        v, w = v / np.linalg.norm(v), w / np.linalg.norm(w)
        stash, rows = snaps[tuple(m["key"])]
        base = dict(kind="w06", snap=i, cursor=m["cursor"], seed=9500 + i, truncate=False,
                    record=False, trace=True, kick_rate=None, hold=0, domain=None,
                    max_steps=HORIZON, snapdata=(stash, rows[-WARM:]))
        base = attach(base, "load", 1000 + i)
        clk = clock_for(base)
        if clk.cold[WARM:].any() or base["camera"]["warm"] != WARM:
            raise ValueError("cold or incomplete fork")
        plan.append(dict(snap=i, **m, physical_seed=base["seed"], push_seed=9401 + i,
                         unit_linear=v.tolist(), unit_angular=w.tolist(), camera=base["camera"],
                         fork_frame=int(clk.frame[WARM]), fork_repeat=bool(clk.repeat[WARM]),
                         fork_depth_ms=float(clk.depth_ms[WARM]), fork_rgb_ms=float(clk.rgb_ms[WARM])))
        for p, (name, (lin, ang, n)) in enumerate(PUSH.items()):
            kicks = [dict(step=t, linear_m_s=(v * lin).tolist(), angular_rad_s=(w * ang).tolist())
                     for t in range(1, n + 1)]
            for d, mode in enumerate(MODES):
                jobs.append(dict(base, id=6_200_000 + 100 * i + 10 * p + d, mode=mode, push=name,
                                 beta=float(mode == "teacher"), kicks=kicks))
    return jobs, plan


def make_policy(model, jobs, workers, K):
    """Clone the same post-k=0 camera ring, GRU and action across all 12 branches.

    Kicks start AFTER control 1. The Stage 1 workers supply the same 32 real
    preceding frames on each reset. Only the first branch needs to render them.
    """
    import torch
    from l4_cpu import StudentRunner
    by_id = {j["id"]: j for j in jobs}
    # freeze_obj changes the simulator input to D435, not the policy features.
    registered = [dict(j, mode="live") if j["mode"] == "freeze_obj" else j for j in jobs]
    runner = StudentRunner(model, workers * K, jobs=registered)
    stream, hist = runner.stream, runner.stream.history
    forks, audit = {}, {}

    @torch.inference_mode()
    def policy(entries):
        run, masters, copies = [], {}, []
        for key, row in entries:
            job = by_id[row["job"]]
            i = job["snap"]
            if row["k"] == 0:
                initial = digest(row[k] for k in ("x", "geo", "obj", "goal"))
                if i in audit:
                    if initial != audit[i]["initial_sha256"]:
                        raise RuntimeError(f"different fork state at {i}")
                    copies.append((key, job))
                    continue
                masters[i] = (key, row)
                audit[i] = dict(snap=i, initial_sha256=initial, copies=0)
            elif job["mode"] == "freeze_obj":
                # Freeze object pose at the fork before both exposure interpolations.
                # Pre-fork history, hands, visibility, RGB, noise and clock remain live.
                row = dict(row, obj=forks[i]["obj"])
            run.append((key, row))
        actions = runner(run, K)
        for i, (key, row) in masters.items():
            slot = key[0] * K + key[1]
            if not (stream.times[slot] == hist.steps[slot] == WARM + 1):
                raise RuntimeError("fork clock mismatch")
            cache = {k: v[slot].clone() for k, v in stream.cached.items()}
            forks[i] = dict(obj=row["obj"].copy(), action=actions[key].copy(), cache=cache,
                            h=runner.h[:, slot].clone(), geo_ring=hist.geo[slot].clone(),
                            obj_ring=hist.obj[slot].clone())
            audit[i].update(valid=int(cache["keep"].sum()), first_action_sha256=digest([actions[key]]),
                            first_cloud_sha256=digest([cache["cloud"].cpu().numpy()]))
            if not audit[i]["valid"]:
                raise RuntimeError("empty first cloud")
        for key, job in copies:
            slot, i, jid = key[0] * K + key[1], job["snap"], job["id"]
            f = forks[i]
            stream.reset(slot, runner.seeds[jid], runner.clocks[jid])
            stream.times[slot] = hist.steps[slot] = WARM + 1
            hist.geo[slot].copy_(f["geo_ring"])
            hist.obj[slot].copy_(f["obj_ring"])
            for k, v in f["cache"].items():
                stream.cached[k][slot].copy_(v)
            runner.active[slot] = jid
            runner.h[:, slot].copy_(f["h"])
            runner.first.pop(slot, None)
            if job["mode"] == "freeze_cur":
                runner.first[slot] = f["cache"]["cloud"]
            actions[key] = f["action"]
            audit[i]["copies"] += 1
        return actions

    return policy, audit


def recovery(row):
    """Original W06 classification on rounded pool traces, with event timing added."""
    p, r = (np.asarray(row["trace"][k], float) for k in ("pos", "rot"))
    bad = (p > 10) | (r > 15)
    if not len(bad):
        return dict(status="terminated")
    if not bad.any():
        return dict(status="never_out")
    first, streak = int(np.argmax(bad)), 0
    for t in range(first, len(bad)):
        streak = 0 if bad[t] else streak + 1
        if streak == 10:
            return dict(status="recovered", first_out=first + 1, return_start=t - 8,
                        return_confirm=t + 1, out_to_return=t - 9 - first)
    status = "short" if len(p) < HORIZON else "not_recovered"
    return dict(status="terminated" if row["terminated"] else status, first_out=first + 1)


def median(x):
    valid = [v for v in x if v is not None]
    return float(np.median(valid)) if valid else None


def summarize(rows, n):
    by = {(r["snap"], r["push"], r["mode"]): r for r in rows}
    if len(by) != len(rows) or len(rows) != n * len(PUSH) * len(MODES):
        raise ValueError("incomplete W06 panel")
    summary = {}
    for push in PUSH:
        o = {}
        for mode in MODES:
            cases = [by[i, push, mode] for i in range(n)]
            rec = [c["recovery"] for c in cases]
            o[mode] = dict(n=n, recovery=dict(Counter(r["status"] for r in rec)),
                           full_150=sum(c["steps"] == HORIZON for c in cases),
                           terminated=sum(c["terminated"] for c in cases),
                           out_of_band=sum("first_out" in r for r in rec),
                           out_to_return_median_steps=median(r.get("out_to_return") for r in rec),
                           final_10_in_band=sum(c["final_10_in_band"] for c in cases))
            if push == "none":
                continue
            for i, c in enumerate(cases):
                base = by[i, "none", mode]
                k = min(FIRST, c["steps"], base["steps"])
                c["paired_steps"] = k
                for key in ("pos", "rot"):
                    a, b = (np.asarray(x["trace"][key][:k], float) for x in (c, base))
                    c["d_" + key] = float((a - b).mean()) if k else None
            o[mode].update(full_pairs_50=sum(c["paired_steps"] == FIRST for c in cases),
                           new_pos_mm_median=median(c["d_pos"] for c in cases),
                           new_rot_deg_median=median(c["d_rot"] for c in cases))
        if push != "none":
            for frozen in ("freeze_obj", "freeze_cur"):
                pairs = [(by[i, push, frozen], by[i, push, "live"]) for i in range(n)]
                gain = dict(n=n, full_pairs_50=sum(min(a["paired_steps"], b["paired_steps"]) == FIRST
                                                    for a, b in pairs))
                for key in ("pos", "rot"):
                    diff = [a["d_" + key] - b["d_" + key] for a, b in pairs
                            if min(a["paired_steps"], b["paired_steps"]) > 0]
                    gain[key + "_valid"] = len(diff)
                    gain[key + "_improved"] = sum(v > 0 for v in diff)
                    gain[key + "_median"] = median(diff)
                o["gain_live_vs_" + frozen] = gain
        summary[push] = o
    return summary


def annotate(rows, jobs):
    by = {j["id"]: j for j in jobs}
    if len(rows) != len(jobs) or {r["id"] for r in rows} != by.keys():
        raise RuntimeError("unpaired job IDs")
    for r in rows:
        j, n = by[r["id"]], r["steps"]
        t = r["trace"]
        if (r["mode"] != j["mode"] or r["beta"] != j["beta"]
                or r["teacher_frac"] != (j["beta"] if n else None)
                or not 0 <= n <= HORIZON or any(len(t[k]) != n for k in ("pos", "rot", "cursor"))
                or not np.isfinite([t["pos"], t["rot"]]).all()
                or (n and t["cursor"][0] != j["cursor"] + 1)):
            raise RuntimeError(f"invalid rollout {j['id']}")
        r.update(snap=j["snap"], cursor=j["cursor"], push=j["push"],
                 terminated=r["reason"] not in ("cap", "end"),
                 final_10_in_band=n == HORIZON and max(t["pos"][-10:]) <= 10 and max(t["rot"][-10:]) <= 15)
        r["recovery"] = recovery(r)
    return sorted(rows, key=lambda r: r["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--K", type=int, default=8)
    parser.add_argument("--bank", type=Path, help="optional trusted original W06 snapshot directory")
    args = parser.parse_args()
    if min(args.workers, args.K) < 1 or not args.checkpoint.is_absolute():
        parser.error("expected positive --workers, --K and absolute --checkpoint")
    import torch
    import pool
    from l4_common import HERE, S1, GT_SHA, R8_SHA, sha, camera_fingerprint, validate_files
    from model import load_student
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(1000)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    if sha(args.checkpoint) != R3_SHA:
        raise ValueError("not the audited L4 R3 export")
    validate_files()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("use an empty output directory")
    model, ck = load_student(args.checkpoint, device="cuda")
    model.eval().requires_grad_(False)
    if (ck["round"], ck["level"], ck["arch"], ck["teacher_sha256"], ck["source_sha256"]) != (
            3, "L4", "D", GT_SHA, R8_SHA):
        raise ValueError("unexpected export metadata")
    files = [Path(__file__).resolve(), HERE / "l4_cpu.py", HERE / "l4_common.py", HERE / "observer.py",
             HERE / "projector.py", HERE / "timing.py", S1 / "pool.py", S1 / "model.py", S1 / "simcore.py"]
    meta = dict(checkpoint=str(args.checkpoint), sha256=R3_SHA, teacher_sha256=GT_SHA,
                workers=args.workers, K=args.K, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                code={str(f.relative_to(HERE.parent)): sha(f) for f in files}, camera=camera_fingerprint(),
                bank_source=str(args.bank) if args.bank else "rebuilt from Stage 1 protocol",
                profile="load", pushes=PUSH, warm=WARM, horizon=HORIZON, first_window=FIRST,
                inference="native CPU physics, async CUDA L4, shared fork action and GRU")
    log("W06 bank", meta["bank_source"])
    if args.bank:
        raw, snaps = json.loads((args.bank / "bank.json").read_text()), read_shards(args.bank)
    else:
        raw, snaps = collect_bank(args.workers, out)
    bank = bank_info(raw, snaps)
    dump(out / "bank.json", bank)
    n = len(bank["keep"])
    log("stable snapshots", n, "expected 104", "count match", bank["count_matches"])
    jobs, plan = branches(bank["keep"], snaps)
    dump(out / "plan.json", plan)
    del snaps
    slot = pool.Slot()
    pool._reset(slot, jobs[0])
    meta["friction"] = float(slot.env.domain.factors[0, 0]) * .7
    if abs(meta["friction"] - .22) > 1e-6:
        raise ValueError("wrong reset friction")
    del slot
    native = pool.Pool(args.workers, args.K)
    try:
        teacher = [j for j in jobs if j["mode"] == "teacher"]
        student = [j for j in jobs if j["mode"] != "teacher"]
        policy, audit = make_policy(model, student, args.workers, args.K)
        log("W06 Student", len(student))
        rows, frames, sec = native.run(student, policy, log=log)
        rows = annotate(rows, student)
        if len(audit) != n or any(a["copies"] != 11 for a in audit.values()):
            raise RuntimeError("missing shared prefixes")
        dump(out / "forks.json", [audit[i] for i in range(n)])
        meta.update(student_frames=frames, student_sec=sec)
        log("W06 Teacher", len(teacher))
        tr, frames, sec = native.run(teacher, None, log=log)
        rows.extend(annotate(tr, teacher))
        meta.update(teacher_frames=frames, teacher_sec=sec)
        if any(a or b for a, b in native.flush(None)):
            raise RuntimeError("unexpected training records")
    finally:
        native.close()
    if sha(args.checkpoint) != R3_SHA or any(not torch.equal(v, ck["state"][k])
                                            for k, v in model.state_dict().items()):
        raise RuntimeError("checkpoint or weights changed")
    summary = summarize(rows, n)
    dump(out / "cases.json", sorted(rows, key=lambda r: r["id"]))
    meta.update(snapshots=n, count_matches_104=n == 104, jobs=len(rows), sec=time.monotonic() - start,
                outputs={name: sha(out / name) for name in ("bank.json", "plan.json", "forks.json", "cases.json")})
    dump(out / "summary.json", dict(meta=meta, W06=summary))
    log("W06 saved", out, f"{meta['sec']:.1f}s", json.dumps(summary))


if __name__ == "__main__":
    main()
