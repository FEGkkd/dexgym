"""early.py TAG...: where do robot and simulation part? Median per 0.5 s of wrist errors (believed, lab mm) and finger load per joint, robot runs against all simulated hands (percentile of the robot median)."""
import sys, numpy as np; sys.argv, tags = sys.argv[:1], sys.argv[1:]; import fit as F
np.seterr(all="ignore"); R = F.robot(); th, X = F.load(tags); N = ["turn x", "turn y", "turn z", "pos x", "pos y", "pos z", "Lx", "Ly", "Lz", "Rx", "Ry", "Rz"]; J = [f"{s}{f}{j}" for s in "LR" for f in range(1, 6) for j in range(1, 5)]
for k in ("v42", "s39"):
    m = R[k][0]; s = X[k][0]; print("==", k); print("window start  "+"".join("%12.1f" % (w/2) for w in range(0, 12)))
    for c in range(12):
        a = np.nanmedian(m[..., c], 0)[:12]; p = [100*np.nanmean(s[:, w, c] < a[w]) for w in range(12)]; print("%-8s" % N[c]+"".join("%5.0f/%3.0f%%%s" % (a[w], p[w], "* " if p[w] < 3 or p[w] > 97 else "  ") for w in range(12)))
    print("finger load (command minus reading, deg): robot | simulated median | percentile, joints furthest out, 0-2.5 s"); rows = []
    for j in range(40):
        a = np.nanmedian(m[:, :5, 13+j], 0); b = np.nanmedian(s[:, :5, 13+j], 0); sd = np.nanstd(s[:, :5, 13+j], 0)+.15; rows.append((np.abs((a-b)/sd).mean(), J[j], a.round(1).tolist(), b.round(1).tolist()))
    for r in sorted(rows, reverse=True)[:9]: print("  %.1f sd %s robot %s sim %s" % r)
