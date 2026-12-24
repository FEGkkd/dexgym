import json, sys, glob, math, collections
def rd(f): return {r["name"]: r["result"] == "end" for r in (json.loads(l) for l in open(f, errors="ignore") if l.startswith("{") and '"result"' in l)}
L = "/DATA/dexgym/wristobs/logs/"; base = {}
for f in glob.glob(L+"my_mjw_*.log"): base.update(rd(f))
A = collections.defaultdict(dict)
for f in glob.glob(L+"ma_mjw_c0_*.log"):
    for k, v in rd(f).items(): g, p, i = k.split("__"); A[(g, p)][i] = v
for (g, p), d in sorted(A.items(), key=lambda t: (t[0][1], -sum(t[1].values()))):
    b = {i: base.get(f"{p}__{i}") for i in d}; n = [i for i in d if b[i] is not None]; up = sum(d[i] and not b[i] for i in n); dn = sum(b[i] and not d[i] for i in n); m = up+dn; q = min(1, 2*sum(math.comb(m, k) for k in range(min(up, dn)+1))/2**m) if m else 1
    print("%-10s without %-12s %2d / %2d | with it %2d | better %2d worse %2d p %.3f" % (p, g, sum(d.values()), len(d), sum(b[i] for i in n), up, dn, q))
