"""armid.py: which model turns the wrist commands of the robot runs into the wrists reached? dead time d (controls), first-order lag tau, speed caps. Open loop over the whole run, constant offset per run and axis taken out."""
import numpy as np, itertools; import robot_feat as F; from pathlib import Path; from scipy.spatial.transform import Rotation as Rot
Wm, W = F.Wm, F.W; z = np.load(W+"ruler/robot.npz"); RUNS = [str(r) for r, p, n in zip(z["runs"], z["policy"], z["steps"]) if str(r) > "20261224T12" and n > 600]
def data(r):
    run = Path(W+"ruler/runs/"+r); n = min(700, int((np.load(run/"stamps.npy")[:714, 0] > 0).sum())); c, w = np.load(run/"cmd.npy")[:n, :14].reshape(-1, 2, 7).astype(float), np.load(run/"wrist.npy")[:n].reshape(-1, 2, 7).astype(float); ok = (np.linalg.norm(c[..., 3:], axis=-1) > .5).all(1) & (np.linalg.norm(w[..., 3:], axis=-1) > .5).all(1); n = len(ok) if ok.all() else int(np.argmin(ok)); return c[:n], w[:n]
def model(c, w0, d, tau, v, om):
    n = len(c); o = np.zeros((n, 2, 7)); x = w0.copy(); f = min(1., .02/max(tau, 1e-6))
    for k in range(n):
        o[k] = x; u = c[max(0, k-d)]   # reading at control k is taken before command k goes out
        for s in range(2):
            m = f*(u[s, :3]-x[s, :3]); l = np.linalg.norm(m); m *= min(1., v*.02/max(l, 1e-12)); q = Rot.from_quat(x[s, 3:]); t = f*(Rot.from_quat(u[s, 3:])*q.inv()).as_rotvec(); a = np.linalg.norm(t); t *= min(1., om*.02/max(a, 1e-12)); x[s, :3] += m; x[s, 3:] = (Rot.from_rotvec(t)*q).as_quat()
    return o
def score(a):
    r, d, tau, v, om = a; c, w = data(r); o = model(c, w[0], d, tau, v, om); e = 1000*(w[10:, :, :3]-o[10:, :, :3])@Wm.T; m = e.mean(0); t = np.degrees((Rot.from_quat(w[10:, :, 3:].reshape(-1, 4))*Rot.from_quat(o[10:, :, 3:].reshape(-1, 4)).inv()).as_rotvec()).reshape(-1, 2, 3); mt = t.mean(0)
    return np.sqrt(((e-m)**2).sum(-1).mean()), np.sqrt(((t-mt)**2).sum(-1).mean()), m, mt
if __name__ == "__main__":
    print(len(RUNS), "runs"); G = [(0, .1, .22, .85), (0, .1, 9, 99), (0, .12, .22, .85), (3, .04, .3, 1.2), (3, .06, .22, .85), (4, .03, 9, 99), (4, .04, .3, 1.2), (4, .04, 9, 99), (5, .02, 9, 99), (5, .03, 9, 99), (5, .03, .3, 1.2), (6, 1e-6, 9, 99), (5, .03, .22, .85), (3, .06, 9, 99), (2, .08, 9, 99)]
    with F.Pool(12) as p: X = p.map(score, [(r, *g) for g in G for r in RUNS], chunksize=2)
    n = len(RUNS); rows = [(np.median([x[0] for x in X[i*n:i*n+n]]), np.median([x[1] for x in X[i*n:i*n+n]]), g, X[i*n:i*n+n]) for i, g in enumerate(G)]
    for a, b, g, x in sorted(rows, key=lambda r: r[0]): print("dead time %3d ms lag %3d ms caps %5.2f m/s %5.2f rad/s: rms %.2f mm %.2f deg" % (20*g[0], 1000*g[1], g[2], g[3], a, b))
    b = min(rows, key=lambda r: r[0]); M = np.stack([x[2] for x in b[3]]); T = np.stack([x[3] for x in b[3]]); print("reached minus model, lab mm, mean over runs L", M.mean(0)[0].round(1), "R", M.mean(0)[1].round(1), "spread between runs", M.std(0).round(1).tolist(), "deg", T.mean(0).round(2).tolist())
