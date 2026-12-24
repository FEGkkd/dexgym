"""track.py: robot wrists, commanded minus reached (FK of commanded against measured arm joints), lab mm, and the time shift that explains it; and what the simulation has at the same places."""
import sys, json, numpy as np; from pathlib import Path; import robot_feat as F, fit as G
C, g, Wm, W = F.C, F.g, F.Wm, F.W
def one(r):
    run = Path(W+"ruler/runs/"+r); c, j = np.load(run/"cmd.npy")[:714, :14].reshape(-1, 2, 7).astype(float), np.load(run/"wrist.npy")[:714].reshape(-1, 2, 7).astype(float); n = min(700, int((np.load(run/"stamps.npy")[:714, 0] > 0).sum()))
    a, b = c[:n, :, :3], j[:n, :, :3]; return 1000*((a-b)@Wm.T), 1000*(b@Wm.T), 1000*(a@Wm.T)
RR = "20261224T201827 20261224T201943 20261224T202123 20261224T202256 20261224T202530 20261224T202755".split()
with F.Pool(6) as p: X = p.map(one, RR)
E = np.nanmedian(np.stack([x[0][:560] for x in X]), 0); print("commanded minus reached, lab mm, median of 6 runs, per 0.5 s (0 to 6 s)")
for s in range(2):
    for a in range(3): print("LR"[s]+"xyz"[a], " ".join("%5.1f" % E[k:k+25, s, a].mean() for k in range(0, 300, 25)))
print("best delay in controls between command and reached path per axis, and what is left (rms mm, mean mm)")
for s in range(2):
    for a in range(3):
        o = []
        for x in X:
            e = [np.sqrt(np.mean((x[1][20:500, s, a]-x[2][20-d:500-d, s, a])**2)) for d in range(0, 16)]; d = int(np.argmin(e)); o.append((d, e[d], np.mean(x[1][20:500, s, a]-x[2][20-d:500-d, s, a])))
        print("LR"[s]+"xyz"[a], np.median(o, 0).round(2).tolist())
