"""ablsum.py ABL KNOWN: every policy on all fitted hands and on those that agree with the robot (v42 and h1 through; s39 and x41 not)."""
import sys, numpy as np; W = "/DATA/dexgym/wristobs/tmp/m2/c/"; a, k = (np.load(W+x+".npz", allow_pickle=True) for x in sys.argv[1:3]); m, mk = int(a["m"]), int(k["m"]); q = min(m, mk)
g = {str(n): k["good"][i*mk:i*mk+mk][:q] for i, n in enumerate(k["names"])}; sel = g["v42"] & g["h1"]; hard = sel & ~g["s39"] & ~g["x41"]; print("hands", q, "agree with successes", sel.sum(), "and with all failures", hard.sum())
for i, n in enumerate(a["names"]):
    x, t = a["good"][i*m:i*m+m], a["at"][i*m:i*m+m]/50; e = [round(100*np.mean((t >= lo) & (t < hi))) for lo, hi in ((0, 4.6), (4.6, 5.8), (5.8, 8.6), (8.6, 10.6), (10.6, 99))]; print("%-10s all %3.0f %% | agreeing %3.0f %% | lost before 4.6/5.8/8.6/10.6/later" % (n, 100*x.mean(), 100*x[:q][sel].mean()), e, "| stop/drop", int((a["kind"][i*m:i*m+m] == 1).sum()))
