"""Recompute public S0 results. Optional offline weight checks never deserialize a model."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TOOLS = HERE.parents[2] / "tools"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def weights(root):
    records = load(HERE / "weights.json")
    check(len(records) == 3, "expected three policies")
    sums = "".join(f"{r['sha256']}  {r['path']}\n" for r in records)
    check(sums == (HERE / "weights.sha256").read_text(), "checksum manifests differ")
    if root is not None:
        for rec in records:
            path = root / rec["path"]
            check(path.stat().st_size == rec["bytes"], f"{path}: size mismatch")
            check(hashlib.sha256(path.read_bytes()).hexdigest() == rec["sha256"], f"{path}: SHA-256")
            print(f"OK  {path.name}")
    return [rec["sha256"] for rec in records]


def check_sources(run):
    for name, digest in run["code"].items():
        p = TOOLS / name
        if not p.exists():
            p = p.parent / "cloud" / p.name
        data = p.read_bytes().replace(b"\r\n", b"\n")
        if name == "s0_fixed_1219/simcore.py":
            # Same relocation as pack_l4.build(), on the in-memory copy only.
            data = data.replace(b"G = Path('/home/ubuntu/dexgym/worktrees/cube1-gt')",
                                b"G = Path(__file__).resolve().parents[2] / 'worktrees/cube1-gt'")
        check(hashlib.sha256(data).hexdigest() == digest, name)
    print(f"L4 source fingerprints match: {len(run['code'])}")


def check_cases():
    summary = load(RESULTS / "acceptance.json")
    cases = rows(RESULTS / "acceptance_cases.csv")
    check(len(cases) == summary["input_rows"], "incomplete case table")
    for suite in ("E2", "E3"):
        for profile, scores in summary[suite].items():
            for mode, score in ({"live": scores} if suite == "E2" else scores).items():
                subset = [r for r in cases if r["suite"] == suite and r["mode"] == mode and
                          (r["in_mixed"] == "True" if profile == "mixed" else r["profile"] == profile)]
                tag = f"{suite} {profile} {mode}"
                check(len(subset) == len({r["case_index"] for r in subset}) == score["cases"], tag)
                count = sum(r["complete"] == "True" for r in subset)
                check(count == score["complete"], tag + " completions")
                check(sum(int(r["ok"]) for r in subset) == score["ok"], tag + " in-band steps")
                check(all(abs(float(r["effective_mu"]) - 0.22) < 1e-6 for r in subset), tag + " friction")
                if suite == "E2" or profile == "load":
                    print(f"{tag}: {count}/{len(subset)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-root", type=Path, help="Local dexgym directory containing all three policies")
    teacher, r8, r3 = weights(parser.parse_args().weights_root)
    run = load(RESULTS / "L4_RUN.config.json")
    check((teacher, r8) == (run["teacher_sha256"], run["init_sha256"]), "L4 input policy hashes")
    check_sources(run)
    s1 = load(RESULTS / "s1_final.json")
    check(s1["gate"]["pass"] and s1["E1"]["steps"] == 944 and s1["E2"]["complete"] == 180, "S1-D")
    check_cases()
    field = load(RESULTS / "sim2sim_field_1000.json")
    check(field["policy"] == r3 and field["steps"] == 944 and field["good"] == 899, "Sim2Sim")
    timing = sorted((RESULTS / "timing").glob("*.csv"))
    ticks = [rows(f) for f in timing]
    check(len(ticks) == 6 and all(len(run) == 944 for run in ticks), "incomplete timing data")
    finish = [float(r["finish"]) for run in ticks for r in run]
    print(f"Read-only replay: {len(finish)} ticks, max {max(finish):.3f} ms, >20 ms: {sum(t > 20 for t in finish)}")


if __name__ == "__main__":
    main()
