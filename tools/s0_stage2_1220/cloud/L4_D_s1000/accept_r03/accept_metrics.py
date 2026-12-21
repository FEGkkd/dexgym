"""Offline L4 acceptance tables. Standard library only. No simulation or training.

python accept_metrics.py --root DIR [--out DIR] [--strict]
Each E2_PROFILE, E3_PROFILE or REPEAT_PROFILE.json contains jobs and cases
keyed by id, with a control-rate trace in each case. Repeats 1/2 supplement
E2 run 0. Missing panels are allowed for interim inspection unless --strict.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median, stdev

PROFILES = ("teacher", "normal", "busy", "load")
DISPLAY = ("mixed", *PROFILES)
E3 = ("live", "freeze_cur", "freeze_tgt", "freeze_tgt_pos")
E3_GROUPS = ("nominal", "offset_hard", "kick_angular_hard")
REPEAT = ("nominal", "multi_start", "stress")
KICKS = ("kick_linear", "kick_angular", "kick_linear_hard", "kick_angular_hard")
WIN, SUST = 150, 10


def med(seq):
    values = list(seq)
    return median(values) if values else None


def fraction(x, y):
    return x / y if y else None


def split(rows, field):
    groups = defaultdict(list)
    for r in rows:
        groups[r[field]].append(r)
    return dict(groups)


def classify(case):
    if case["complete"]:
        return ""
    f = case["end_frame"]
    return "230–270" if 230 <= f <= 270 else "450–540" if 450 <= f <= 540 else "其他"


def event_metrics(band):
    """Index 0 = first control after the impulse. Recovery starts a run of 10."""
    first = next((i for i, ok in enumerate(band) if not ok), None)
    rec = None
    if first is not None:
        run = 0
        for t in range(first, len(band)):
            run = run + 1 if band[t] else 0
            if run == SUST:
                rec = t + 1 - SUST
                break
    return dict(left=first is not None, first_out=first, rec=rec,
                out_to_return=rec - first if rec is not None else None,
                recovered=rec is not None, out_steps=band.count(False),
                end_stable=len(band) >= SUST and all(band[-SUST:]))


def kick_events(row, job, trace, ib):
    # pool._step increments slot.k after appending the error row, then applies
    # kicks[frame + slot.k]. Reference cursor includes start hold; do not use it.
    kicks = sorted(job.get("kicks", []), key=lambda k: k["step"])
    steps = [k["step"] - row["frame"] for k in kicks]
    if len(steps) != len(set(steps)):
        raise ValueError(f"duplicate impulse step in {job['id']}")
    n = len(ib)
    for index, (k, start) in enumerate(zip(kicks, steps)):
        e = {key: row[key] for key in ("suite", "profile", "mode", "rep", "id", "case_index",
                                       "group", "frame", "complete", "final_ok", "reason", "end_frame")}
        e.update(step=k["step"], kick_index=index, trace_index=start, observed=1 <= start < n,
                 linear_m_s=math.hypot(*k["linear_m_s"]), angular_rad_s=math.hypot(*k["angular_rad_s"]))
        if not e["observed"]:
            yield e
            continue
        next_kick = steps[index + 1] if index + 1 < len(steps) else math.inf
        end = min(n, start + WIN, next_kick)
        stop = ("full" if end == start + WIN else "next_kick" if end < n else
                "reference_end" if row["complete"] else "early_stop")
        e.update(stable=start >= SUST and all(ib[start-SUST:start]), window=end-start, stop=stop,
                 peak_pos=max(trace["pos"][start:end]), peak_rot=max(trace["rot"][start:end]),
                 **event_metrics(ib[start:end]))
        yield e


def make_row(suite, profile, job, c):
    idx, mode, rep = job["case_index"], job["mode"], job["rep"]
    frame, hold = job.get("frame", 0), job.get("hold", 0)
    planned = 944 + hold - frame
    cam = job.get("camera") or {}
    n = c["steps"]
    err = f"{suite}_{profile} job {job['id']}"
    if (idx not in range(185) or job.get("index", idx) != idx or job["profile"] != profile
            or job["group"] != c["group"] or frame != c["frame"] or mode != c["mode"]
            or rep not in ((1, 2) if suite == "REPEAT" else (0,))
            or cam.get("profile", profile) != profile or cam.get("steps", planned) != planned
            or (suite != "E3" and mode != "live")
            or (suite == "REPEAT" and job["group"] not in REPEAT)
            or (suite == "E3" and mode in E3 and job["group"] not in E3_GROUPS)
            or not math.isclose(c.get("effective_mu", 0.22), 0.22, abs_tol=1e-6)
            or (job.get("domain") and job["domain"][0] != 1)
            or c.get("beta", job["beta"]) != int(profile == "teacher")
            or (n and c.get("teacher_frac") not in (None, int(profile == "teacher")))
            or not 0 <= c["ok"] <= n <= planned
            or c["complete"] != (n == planned and c["reason"] == "end")):
        raise ValueError(f"{err}: inconsistent job, action source, or length")
    tr = c["trace"]
    pos, rot = tr["pos"], tr["rot"]
    if (len(pos) != n or len(rot) != n or len(tr["cursor"]) != n
            or not all(math.isfinite(v) for a in (pos, rot) for v in a)):
        raise ValueError(f"{err}: invalid trace")
    rounded = [p <= 10 and r <= 15 for p, r in zip(pos, rot)]
    ib = tr.get("in_band", rounded)
    if "in_band" in tr and (len(ib) != n or bool(n and ib[-1]) != c["final_ok"]
                            or sum(v for v, t in zip(ib, tr["cursor"]) if t >= hold) != c["ok"]):
        raise ValueError(f"{err}: in_band contradicts raw summary")
    row = dict(suite=suite, profile=profile, mode=mode, rep=rep, case_index=idx,
               in_mixed=profile == PROFILES[1 + idx % 3],
               id=job["id"], group=job["group"], frame=frame, hold=hold,
               seed=cam.get("seed"), start_ms=cam.get("start_ms"), planned_steps=planned,
               effective_mu=c.get("effective_mu"), reused_live=suite == "E3" and mode == "live",
               complete=c["complete"], final_ok=c["final_ok"],
               complete_final_ok=c["complete"] and c["final_ok"], steps=n, ok=c["ok"],
               reason=c["reason"], end_frame=c["end_frame"], failure_segment=classify(c),
               onset=c.get("onset"), pos_rms=c.get("pos_rms"), rot_rms=c.get("rot_rms"),
               last_pos=pos[-1] if n else None, last_rot=rot[-1] if n else None,
               exact_band="in_band" in tr, rounding_flips=sum(a != b for a, b in zip(rounded, ib)))
    events = list(kick_events(row, job, tr, ib))
    row.update(scheduled_kicks=len(events), observed_kicks=sum(e["observed"] for e in events))
    legacy = events if ib == rounded else list(kick_events(row, job, tr, rounded))
    return row, events, legacy


def read_panels(root):
    rows, events, legacy, missing, hashes = [], [], [], [], {}
    physical, cameras, seen, live, locked = {}, {}, set(), {}, {}
    protocol_file = root / "protocol.json"
    protocol_sha = None
    if protocol_file.is_file():
        raw = protocol_file.read_bytes()
        protocol = json.loads(raw)
        protocol_sha = hashes[protocol_file.name] = hashlib.sha256(raw).hexdigest()
        if protocol["friction"] != .22:
            raise ValueError("unexpected locked friction")
        for p in PROFILES:
            path = root / f"jobs_{p}.json"
            if path.is_file():
                raw = path.read_bytes()
                hashes[path.name] = hashlib.sha256(raw).hexdigest()
                if hashes[path.name] != protocol["jobs_sha256"][p]:
                    raise ValueError(f"{path}: lock mismatch")
                locked[p] = json.loads(raw)
    for suite in ("E2", "E3", "REPEAT"):
        for p in PROFILES:
            if suite == "E3" and p == "teacher":
                continue
            file = root / f"{suite}_{p}.json"
            if not file.is_file():
                missing.append(file.name)
                continue
            raw = file.read_bytes()
            hashes[file.name] = hashlib.sha256(raw).hexdigest()
            data = json.loads(raw)
            if "protocol_sha" in data:
                protocol_sha = protocol_sha or data["protocol_sha"]
                if protocol_sha != data["protocol_sha"]:
                    raise ValueError(f"{file}: inconsistent protocol hash")
                if any("effective_mu" not in c or "in_band" not in c["trace"] for c in data["cases"]):
                    raise ValueError(f"{file}: missing friction or exact mask")
            if p in locked and data["jobs"] != locked[p][suite]:
                raise ValueError(f"{file}: jobs differ from locked panel")
            cases = {c["id"]: c for c in data["cases"]}
            ids = {j["id"] for j in data["jobs"]}
            if not ids or ids != cases.keys() or len(ids) != len(data["jobs"]) or len(ids) != len(data["cases"]):
                raise ValueError(f"{file}: duplicate or unpaired id")
            for j in data["jobs"]:
                r, ev, old = make_row(suite, p, j, cases[j["id"]])
                i = r["case_index"]
                key = (suite, p, r["mode"], r["rep"], i)
                if key in seen:
                    raise ValueError(f"duplicate case {key}")
                seen.add(key)
                signature = [j.get(k) for k in ("group", "frame", "hold", "pose", "domain", "kicks", "rigid", "seed")]
                if physical.setdefault(i, signature) != signature:
                    raise ValueError(f"physical conditions changed for {key}")
                if suite in ("E2", "E3") and cameras.setdefault((p, i), j.get("camera")) != j.get("camera"):
                    raise ValueError(f"E3 sensor plan changed for {key}")
                if r["group"] in E3_GROUPS and r["mode"] == "live" and not r["rep"]:
                    case = cases[j["id"]]
                    if live.setdefault((p, i), case) != case:
                        raise ValueError(f"{key}: live not identical to E2")
                rows.append(r)
                events.extend(ev)
                legacy.extend(old)
    if not rows:
        raise ValueError(f"no acceptance panels in {root}")
    return rows, events, legacy, missing, hashes


def totals(rows):
    fields = ("complete", "final_ok", "complete_final_ok", "ok", "steps", "planned_steps")
    d = {k: sum(r[k] for r in rows) for k in fields}
    return dict(cases=len(rows), **d, steps_median=med(r["steps"] for r in rows),
                scheduled_kicks=sum(r["scheduled_kicks"] for r in rows),
                observed_kicks=sum(r["observed_kicks"] for r in rows),
                ok_mean=d["ok"] / len(rows), ok_per_planned=fraction(d["ok"], d["planned_steps"]),
                ok_per_executed=fraction(d["ok"], d["steps"]))


def summary(rows):
    failures = [r for r in rows if not r["complete"]]
    return dict(**totals(rows), groups={g: totals(v) for g, v in split(rows, "group").items()},
                fail_segments=Counter(r["failure_segment"] for r in failures),
                fail_reasons=Counter(r["reason"] for r in failures),
                failed_indices=sorted(r["case_index"] for r in failures))


def paired_cases(a, b):
    x, y = ({r["case_index"]: r for r in side} for side in (a, b))
    common = sorted(x.keys() & y.keys())
    d = dict(cases=len(common), delta_ok=sum(x[i]["ok"] - y[i]["ok"] for i in common))
    for field in ("complete", "complete_final_ok"):
        groups = {k: [] for k in ("both", "only_a", "only_b", "neither")}
        for i in common:
            left, right = x[i][field], y[i][field]
            groups["both" if left and right else "only_a" if left else "only_b" if right else "neither"].append(i)
        d[field] = dict(**{k: len(v) for k, v in groups.items()},
                        only_a_indices=groups["only_a"], only_b_indices=groups["only_b"])
    return d


def repeat_summary(rows):
    result = {}
    for g, subset in split(rows, "group").items():
        if g not in REPEAT:
            continue
        runs = split(subset, "rep")
        indices = [set(r["case_index"] for r in v) for v in runs.values()]
        if set(runs) != {0, 1, 2} or len(set.intersection(*indices)) != len(set.union(*indices)):
            continue
        by_index = split(subset, "case_index")
        flips = sorted(i for i, v in by_index.items() if len({r["complete"] for r in v}) > 1)
        sums = [totals(runs[i]) for i in range(3)]
        stats = {key + "_per_run": [v[key] for v in sums]
                 for key in ("complete", "final_ok", "complete_final_ok", "ok", "ok_mean")}
        result[g] = dict(cases=len(indices[0]), **stats, cases_flipping=len(flips),
                         flip_indices=flips, complete_std=stdev(stats["complete_per_run"]))
    return result


def event_sets(events):
    groups = split(events, "group")
    groups["kick"] = [e for e in events if e["group"] in KICKS]
    return groups


def kick_summary(events):
    left = [e for e in events if e["left"]]
    rec = [e for e in left if e["recovered"]]
    missed = [e for e in left if not e["recovered"]]
    return dict(kicks=len(events), cases=len({e["case_index"] for e in events}),
                no_exit=len(events)-len(left), left_band=len(left), recovered_after_leaving=len(rec),
                recovered_fraction=fraction(len(rec), len(left)),
                recover_steps_median=med(e["rec"] for e in rec),
                out_to_return_median=med(e["out_to_return"] for e in rec),
                first_out_median=med(e["first_out"] for e in left),
                peak_pos_median=med(e["peak_pos"] for e in events),
                peak_rot_median=med(e["peak_rot"] for e in events),
                still_stable_last10=sum(e["end_stable"] for e in rec),
                recovered_and_completed=sum(e["complete"] for e in rec),
                windows=Counter(e["stop"] for e in events),
                not_recovered=Counter(e["stop"] for e in missed))


def recovery(events):
    out = {}
    for name, scheduled in event_sets(events).items():
        observed = [e for e in scheduled if e["observed"]]
        stable = [e for e in observed if e["stable"]]
        out[name] = dict(scheduled=len(scheduled), unobserved=len(scheduled)-len(observed),
                         all=kick_summary(observed), stable=kick_summary(stable),
                         stable_full=kick_summary([e for e in stable if e["stop"] == "full"]))
    return out


def paired_events(a, b):
    x, y = ({(e["case_index"], e["step"]): e for e in side} for side in (a, b))
    observed = [(x[k], y[k]) for k in sorted(x.keys() & y.keys()) if x[k]["observed"] and y[k]["observed"]]
    stable = [(u, v) for u, v in observed if u["stable"] and v["stable"]]

    def compare(pairs):
        left = [(u, v) for u, v in pairs if u["left"] and v["left"]]
        rec = [(u, v) for u, v in left if u["recovered"] and v["recovered"]]
        a_rec = sum(u["recovered"] for u, v in left)
        b_rec = sum(v["recovered"] for u, v in left)
        return dict(both_stable=len(pairs), a_left=sum(u["left"] for u, v in pairs),
                    b_left=sum(v["left"] for u, v in pairs), both_left=len(left),
                    a_recovered=a_rec, b_recovered=b_rec, both_recovered=len(rec),
                    only_a=a_rec-len(rec), only_b=b_rec-len(rec), neither=len(left)-a_rec-b_rec+len(rec),
                    rec_delta_median=med(u["rec"]-v["rec"] for u, v in rec),
                    a_rec_median=med(u["rec"] for u, v in rec), b_rec_median=med(v["rec"] for u, v in rec))

    return dict(both_observed=len(observed), **compare(stable),
                full=compare([(u, v) for u, v in stable if u["stop"] == v["stop"] == "full"]))


def profiles(rows, suite):
    groups = split([r for r in rows if r["suite"] == suite], "profile")
    if all(p in groups for p in PROFILES[1:]):
        groups["mixed"] = [r for p in PROFILES[1:] for r in groups[p] if p == PROFILES[1+r["case_index"] % 3]]
    return {p: groups[p] for p in DISPLAY if groups.get(p)}


def gates(e2, e3, reps):
    valid = {r["case_index"] for r in e2} == set(range(185)) and len(e2) == 185
    nom = reps.get("nominal", {})
    g = dict(E1=nom.get("complete_final_ok_per_run") == [1, 1, 1] if nom else None,
             E2=sum(r["complete"] for r in e2) >= 156 if valid else None,
             E2_target=sum(r["complete"] for r in e2) >= 170 if valid else None,
             E3_complete=None, E3_ok=None, E3=None)
    live, frozen = e3.get("live", []), e3.get("freeze_cur", [])
    if len(live) == len(frozen) == 23 and {r["case_index"] for r in live} == {r["case_index"] for r in frozen}:
        a, b = totals(live), totals(frozen)
        g.update(E3_complete=2*b["complete"] <= a["complete"], E3_ok=4*b["ok"] <= 3*a["ok"],
                 frozen_complete_ratio=fraction(b["complete"], a["complete"]),
                 ok_drop_fraction=fraction(a["ok"] - b["ok"], a["ok"]))
        g["E3"] = g["E3_complete"] or g["E3_ok"]
    return g


def analyze(root, strict):
    rows, events, legacy, missing, hashes = read_panels(root)
    e2, repeat, e3 = (profiles(rows, s) for s in ("E2", "REPEAT", "E3"))
    ev, ev_old, rep_ev = profiles(events, "E2"), profiles(legacy, "E2"), profiles(events, "REPEAT")
    problems = [f"missing {f}" for f in missing]
    result = dict(sha256=hashes, issues=problems, input_rows=len(rows),
                  exact_band_rows=sum(r["exact_band"] for r in rows),
                  reused_live_rows=sum(r["reused_live"] for r in rows),
                  executed_rollouts=sum(not r["reused_live"] for r in rows),
                  rounding_flips=sum(r["rounding_flips"] for r in rows),
                  E2={}, E3={}, repeat={}, gate={}, paired={}, paired_E3={},
                  kicks={}, kicks_rounded={}, paired_kicks={}, repeat_kicks={})
    for p in DISPLAY:
        if p not in e2 and p not in e3:
            continue
        base = e2.get(p, [])
        if base:
            result["E2"][p] = summary(base)
            if (len(base) != 185 or len({r["case_index"] for r in base}) != 185
                    or Counter(r["group"] for r in base if r["group"] in REPEAT)
                    != {"nominal": 1, "multi_start": 34, "stress": 40}):
                problems.append(f"{p} E2 incomplete or unexpected group counts")
            result["repeat"][p] = repeat_summary(base + repeat.get(p, []))
            if p in repeat and set(result["repeat"][p]) != set(REPEAT):
                problems.append(f"{p} unmatched repeat cases")
            result["kicks"][p] = recovery(ev.get(p, []))
            result["kicks_rounded"][p] = recovery(ev_old.get(p, []))
            rep_events = rep_ev.get(p, [])
            if rep_events:
                result["repeat_kicks"][p] = {
                    rep: recovery(v)["stress"]["stable"] for rep, v in
                    split([e for e in ev.get(p, [])+rep_events if e["group"] == "stress"], "rep").items()}
        modes = split(e3.get(p, []), "mode")
        if modes:
            expected = [r for r in base if r["group"] in E3_GROUPS]
            if "live" not in modes and expected:
                modes["live"] = expected
            ref = {r["case_index"] for r in expected or modes.get("live", [])}
            if len(ref) != 23 or any({r["case_index"] for r in modes.get(m, [])} != ref for m in E3):
                problems.append(f"{p} expected same 23 cases in each required E3 mode")
            result["E3"][p] = {m: summary(v) for m, v in modes.items()}
            result["paired_E3"][p] = {m: paired_cases(v, modes["live"]) for m, v in modes.items()
                                      if "live" in modes and m != "live"}
        if p != "teacher":
            result["gate"][p] = gates(base, modes, result["repeat"].get(p, {}))
    for a, b in combinations(("mixed", "load", "busy", "normal", "teacher"), 2):
        if a not in e2 or b not in e2 or (a == "mixed" and b != "teacher"):
            continue
        key = a + "_vs_" + b
        result["paired"][key] = paired_cases(e2[a], e2[b])
        x, y = event_sets(ev.get(a, [])), event_sets(ev.get(b, []))
        result["paired_kicks"][key] = {g: paired_events(x[g], y[g]) for g in x if g in y}
    if strict and problems:
        raise ValueError("; ".join(problems))
    return result, rows, events


def markdown(d):
    lines = ["# L4 R3 闭环验收", ""]
    if d["issues"]:
        lines += ["**阶段结果，面板未齐。** " + "，".join(d["issues"]), ""]

    def table(title, header, rows):
        lines.extend(["## " + title, "", "| " + " | ".join(header.split()) + " |",
                      "|" + "---|" * len(header.split())])
        for values in rows:
            lines.append("| " + " | ".join("—" if v is None else str(v) for v in values) + " |")
        lines.append("")

    def yn(v):
        return {True: "通过", False: "未过", None: "—"}[v]

    lines += ["mixed 按任务编号除以 3 的余数 0、1、2 分别选 normal、busy、load。每例只计一次。"
              "末拍取最后执行的控制拍，提前终止也可达标。完成且达标要求跑完并在末拍满足位置 ≤10 mm、旋转 ≤15°。", ""]
    table("E2 总表", "档位 例数 完成 末拍 完成且达标 达标拍 执行拍 计划拍 ≥156 ≥170",
          ([p, v["cases"], v["complete"], v["final_ok"], v["complete_final_ok"], v["ok"], v["steps"],
            v["planned_steps"], yn(d["gate"].get(p, {}).get("E2")), yn(d["gate"].get(p, {}).get("E2_target"))]
           for p, v in d["E2"].items()))
    groups = dict.fromkeys(g for v in d["E2"].values() for g in v["groups"])
    table("E2 分组完成数与末拍达标数", "组 例数 " + " ".join(d["E2"]),
          ([g, next(v["groups"][g]["cases"] for v in d["E2"].values() if g in v["groups"])] +
           [f"{s['complete']} / {s['final_ok']}" if (s := v["groups"].get(g)) else None
            for v in d["E2"].values()] for g in groups))
    table("E2 同例配对", "A_vs_B 都完成 仅A 仅B 都未完成 达标拍差(A−B)",
          ([p, v["complete"]["both"], v["complete"]["only_a"], v["complete"]["only_b"],
            v["complete"]["neither"], v["delta_ok"]] for p, v in d["paired"].items()))
    table("E2 失败所在参考帧", "档位 230–270 450–540 其他",
          ([p] + [v["fail_segments"].get(k, 0) for k in ("230–270", "450–540", "其他")]
           for p, v in d["E2"].items()))
    lines += ["重复第 0 次取 E2，另两次只作稳定性检查和 E1 三次验收。学生切换相机种子，翻转数为三次完成状态不一致的例数。", ""]
    table("重复运行", "档位 组 例数 各次完成 各次完成且达标 翻转",
          ([p, g, v["cases"], v["complete_per_run"], v["complete_final_ok_per_run"], v["cases_flipping"]]
           for p, groups in d["repeat"].items() for g, v in groups.items()))
    lines += ["受推统计使用 E2 第 0 次。kick 合并四种单推，stress 允许一例多推。"
              "推前连续 10 拍达标才进入稳定子集，推后最多观察 150 拍，遇下一推或终止即止。"
              "出带后首次连续 10 拍达标算恢复，时间为首个回稳拍相对推扰的偏移，首个受影响拍记为 0。"
              "未恢复按满窗、下一推、参考结束、提前终止分列。"
              "推后出带也可能与参考运动有关，事件间并非独立。", "",
              f"精确掩码覆盖 {d['exact_band_rows']}/{d['input_rows']} 条记录，其余采用两位小数轨迹。"
              "原轨迹口径见 JSON 的 kicks_rounded，未筛推前稳定的口径见 all。", ""]
    table("推前稳定后的恢复", "档位 组 计划 已观测 稳定 出带 恢复 中位拍 未恢复满窗 下一推 参考结束 提前终止",
          ([p, g, v["scheduled"], v["all"]["kicks"], s["kicks"], s["left_band"],
            s["recovered_after_leaving"], s["recover_steps_median"]] +
           [s["not_recovered"].get(k, 0) for k in ("full", "next_kick", "reference_end", "early_stop")]
           for p, groups in d["kicks"].items() for g, v in groups.items() if g in ("kick", "stress")
           for s in [v["stable"]]))
    lines += ["双方均稳定且均出带后才比较恢复。满窗列另限双方均观察满 150 拍，可能排除提前失败。", ""]
    table("同例同推配对", "A_vs_B 组 均稳定 均出带 A恢复 B恢复 均恢复 满窗均出带 满窗A恢复 满窗B恢复",
          ([p, g, v["both_stable"], v["both_left"], v["a_recovered"], v["b_recovered"], v["both_recovered"],
            v["full"]["both_left"], v["full"]["a_recovered"], v["full"]["b_recovered"]]
           for p, groups in d["paired_kicks"].items() for g, v in groups.items() if g in ("kick", "stress")))
    table("E3 点云干预", "档位 模式 例数 完成 末拍 完成且达标 达标拍 执行拍 已观测推扰/计划",
          ([p, m, v["cases"], v["complete"], v["final_ok"], v["complete_final_ok"], v["ok"], v["steps"],
            f"{v['observed_kicks']}/{v['scheduled_kicks']}"]
           for p, modes in d["E3"].items() for m, v in modes.items()))
    lines += ["E3 比较 freeze_cur 和 live，完成数最多为一半或达标拍总数至少下降 25% 即通过。"
              "live 复用 E2。达标拍总数受提前终止影响，未到推扰时刻即终止的轨迹缺少推后观测。"
              "该干预衡量对当前点云的依赖，不能单独证明推后恢复由视觉反馈造成。", ""]
    table("门槛分项", "档位 E1三次 E2 冻结完成比 完成减半 达标拍降幅 下降≥25% E3任一项",
          ([p, yn(v["E1"]), yn(v["E2"]), pct(v.get("frozen_complete_ratio")), yn(v["E3_complete"]),
            pct(v.get("ok_drop_fraction")), yn(v["E3_ok"]), yn(v["E3"])] for p, v in d["gate"].items()))
    return "\n".join(lines)


def pct(v):
    return f"{v:.1%}" if v is not None else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--strict", action="store_true", help="require all panels and paired cases")
    args = ap.parse_args()
    out = args.out or args.root
    data, rows, events = analyze(args.root, args.strict)
    report = markdown(data)
    out.mkdir(parents=True, exist_ok=True)
    (out / "acceptance.json").write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                                    allow_nan=False) + "\n", encoding="utf-8")
    (out / "acceptance.md").write_text(report, encoding="utf-8")
    for name, records in (("cases", rows), ("events", events)):
        with (out / f"acceptance_{name}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            fields = dict.fromkeys(k for r in records for k in r)
            writer = csv.DictWriter(handle, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows(records)
    print(json.dumps(dict(issues=data["issues"], gate=data["gate"]), indent=2))


if __name__ == "__main__":
    main()
