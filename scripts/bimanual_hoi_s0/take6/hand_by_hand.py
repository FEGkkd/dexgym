"""hand_by_hand.py [GROUP=main] A,A,... B,B,...: two sets of policies (RUN@ITER) on the same hands of the two-arm exam sa1: how many each wins, and hand by hand whether A does better (exact sign test, two-sided)."""
import json, sys
from math import comb
from pathlib import Path
group = next((x[6:] for x in sys.argv[1:] if x.startswith("GROUP=")), "main"); sets = [x.split(",") for x in sys.argv[1:] if not x.startswith("GROUP=")]
where = {p: d for g, p, d in (l.split()[1:4] for l in open("logs/two.log") if l.startswith("sa1 ") and "TWO" not in l) if g == group}   # the newest exam of each


def tries(policy):
    R = [json.loads(l) for l in open(Path(where[policy]) / "results.log", errors="ignore") if l.startswith("{") and '"result"' in l]
    return {r["name"]: (r["result"] == "end", r["result"] == "end" and r["end"][1] <= 30) for r in R}


T = [[tries(p) for p in s] for s in sets]
for s, t in zip(sets, T): print(", ".join(f"{p} {sum(v[1] for v in x.values())}/{len(x)}" for p, x in zip(s, t)), "| mean share won %.2f" % (sum(v[1] for x in t for v in x.values()) / sum(map(len, t))))
if len(T) == 2:
    names = sorted(set.intersection(*(set(x) for t in T for x in t))); share = [{n: sum(x[n][1] for x in t) / len(t) for n in names} for t in T]
    up, down = (sum(s * (share[0][n] - share[1][n]) > 0 for n in names) for s in (1, -1)); m = up + down
    print(f"{len(names)} hands: A better on {up}, B better on {down}, p = {min(1., 2 * sum(comb(m, k) for k in range(min(up, down) + 1)) / 2 ** m) if m else 1.:.3f}")
