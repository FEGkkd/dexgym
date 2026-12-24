"""armid_mj.py GROUP POLICY: the model of armid.py fitted to the arms of the two-arm simulation; prints robot and simulation side by side."""
import sys, glob, numpy as np; import armid as A; from multiprocessing import Pool; from scipy.spatial.transform import Rotation as Rot
D = "/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"
def dat(f): P = np.load(f); n = min(480, len(P)-1); return P[:n, 1:15].reshape(-1, 2, 7).astype(float), P[:n, 15:29].reshape(-1, 2, 7).astype(float)
def sc(a):
    src, f, d, tau, v, om = a; c, w = dat(f) if src else [x[:480] for x in A.data(f)]; o = A.model(c, w[0], d, tau, v, om); e = 1000*(w[10:, :, :3]-o[10:, :, :3]); m = e.mean(0); t = np.degrees((Rot.from_quat(w[10:, :, 3:].reshape(-1, 4))*Rot.from_quat(o[10:, :, 3:].reshape(-1, 4)).inv()).as_rotvec()).reshape(-1, 2, 3)
    return *[np.sqrt(((e-m)[:, s]**2).sum(-1).mean()) for s in (0, 1)], *[np.sqrt(((t-t.mean(0))[:, s]**2).sum(-1).mean()) for s in (0, 1)]
if __name__ == "__main__":
    fs = [f for f in sorted(glob.glob(f"{D}{sys.argv[1]}/{sys.argv[2]}__*/path.npy")) if len(np.load(f)) > 250][:8]; P = np.load(fs[0]); print(len(fs), "simulated runs; time column", P[:4, 0].round(3), "command minus wrist at rest mm", (1000*(P[0, 1:4]-P[0, 15:18])).round(1))
    G = [(d, t, 9, 99) for d in (2, 3, 4, 5, 6, 7) for t in (1e-6, .02, .04, .06, .08)]; R = A.RUNS[-8:]
    with Pool(12) as p:
        for src, F, nm in ((0, R, "robot"), (1, fs, "two-arm")):
            X = np.array(p.map(sc, [(src, f, *g) for g in G for f in F], chunksize=4)).reshape(len(G), len(F), 4); M = np.median(X, 1)
            for i, k in enumerate(("L mm", "R mm", "L deg", "R deg")): o = np.argsort(M[:, i])[:3]; print("%-8s %-6s" % (nm, k), " | ".join("dead %3d + lag %2d ms: %.2f" % (20*G[j][0], 1000*G[j][1], M[j, i]) for j in o))
