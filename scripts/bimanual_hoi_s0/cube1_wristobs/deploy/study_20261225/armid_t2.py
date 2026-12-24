"""armid_t2.py: is the arm of the two-arm simulation as late as the robot's? Both against the same model (dead 80 ms, lag 45 ms, caps 0.22 m/s 0.85 rad/s), half second by half second: more = later than the model."""
import glob, numpy as np, armid as A; from multiprocessing import Pool; from scipy.spatial.transform import Rotation as Rot
D = "/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"; g = lambda x, y: np.degrees(np.linalg.norm((Rot.from_quat(x.reshape(-1, 4))*Rot.from_quat(y.reshape(-1, 4)).inv()).as_rotvec(), axis=-1)).reshape(-1, 2)
def f(r):
    if r.startswith("/"): P = np.load(r); c, w = P[:, 1:15].reshape(-1, 2, 7).astype(float), P[:, 15:29].reshape(-1, 2, 7).astype(float)
    else: c, w = A.data(r)
    n = min(700, len(c)); c, w = c[:n], w[:n]; o = A.model(c, w[0], 4, .045, .22, .85); p = lambda x, y: 1000*np.linalg.norm(x[:, :, :3]-y[:, :, :3], axis=-1); e = p(w, c)-p(o, c); q = g(w[:, :, 3:], c[:, :, 3:])-g(o[:, :, 3:], c[:, :, 3:]); K = lambda x: np.array([[x[i:i+25, h].mean() if i+25 <= n else np.nan for i in range(0, 675, 25)] for h in (0, 1)]); return K(q), K(e), K(p(w, c))
if __name__ == "__main__":
    S = {"robot v42 s39 h1": A.RUNS[-12:], "two-arm k1_07000": sorted(glob.glob(D+"my_mjw_k1_07000/*/path.npy"))[:20], "two-arm k1, no extra delay": sorted(glob.glob(D+"ma_mjw_c0_k1_07000/arm_delay__*/path.npy"))[:20], "two-arm v42": sorted(glob.glob(D+"ma_mjw_c0_*v_42000*/*v_42000*/path.npy")+glob.glob(D+"mx_mjw_v_42000*/v_42000*/path.npy"))[:20]}
    P = lambda a: " ".join("%4.0f" % x if np.isfinite(x) else "   ." for x in a); print("%-34s" % "s", " ".join("%4.0f" % (i*.5) if i % 2 == 0 else "    " for i in range(27)))
    with Pool(12) as p:
        for k, v in S.items():
            if not v: print(k, "none"); continue
            X = p.map(f, v)
            for h, s in ((1, "R"), (0, "L")): print("%-27s %s deg  " % (k, s), P(np.nanmedian([x[0][h] for x in X], 0))); print("%-27s %s mm   " % ("", s), P(np.nanmedian([x[1][h] for x in X], 0)))
