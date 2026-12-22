"""Summarize gt_suite eval dirs: completion, tight-band share, nominal error RMS and a per-segment profile.
usage: profile.py EVAL_DIR [EVAL_DIR ...] [--seg 100]"""
import json, sys
import numpy as np

seg = 100
dirs = [a for a in sys.argv[1:] if not a.startswith("--")]
if "--seg" in sys.argv:
    seg = int(sys.argv[sys.argv.index("--seg") + 1]); dirs.remove(str(seg))
for d in dirs:
    rows = json.load(open(f"{d}/cases.json")); s = json.load(open(f"{d}/summary.json"))["total"]
    n = [r for r in rows if r["group"] == "nominal"]
    line = f"{d.rstrip('/').split('/')[-1]:<34} complete {s['complete']}/{s['cases']} tight {s['ok_tight_fraction_mean']:.2f}"
    if n:
        n = n[0]; t = n["trace"]; f = np.array(t["frame"]); p = np.array(t["position_mm"]); q = np.array(t["rotation_deg"])
        prof = " ".join(f"{a}:{np.median(p[(f>=a)&(f<a+seg)]):.0f}/{np.median(q[(f>=a)&(f<a+seg)]):.0f}"
                        for a in range(0, int(f.max()) + 1, seg) if ((f >= a) & (f < a + seg)).any())
        line += (f" | nominal {'ok' if n['complete'] else 'FAIL@'+str(n['end_frame'])} pos {n['position_mm_rms']:.1f} rot {n['rotation_deg_rms']:.1f}"
                 f" | mm/deg {prof}")
    print(line)
