"""mjsum.py TAG...: two-arm exam on fitted hands: finished, and when the others lost the block."""
import json, sys, collections, re, os
for t in sys.argv[1:]:
    p = f"/DATA/dexgym/wristobs/logs/{t}.log"; R = []
    for l in open(p, errors="ignore"):
        if l.startswith("{") and '"result"' in l:
            try: R.append(json.loads(l))
            except Exception: pass
    c = collections.Counter(r["result"] for r in R); at = sorted(round(r.get("ran_s", 0), 1) for r in R if r["result"] != "end"); print(t, "finished %d of %d" % (c["end"], len(R)), dict(c), "lost at s:", at)

