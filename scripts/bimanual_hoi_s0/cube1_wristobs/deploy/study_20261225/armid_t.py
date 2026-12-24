"""armid_t.py: where along the clip does the training's arm model (dead time, lag, wrist speed caps) differ from the robot's right and left wrist? rotation lag in deg per half second, for several rotation caps."""
import numpy as np, armid as A; from multiprocessing import Pool; from scipy.spatial.transform import Rotation as Rot
R = A.RUNS[-12:]; V = [(4, .045, .22, .85), (4, .045, .22, .6), (4, .045, .22, 9), (4, .045, 9, 9), (6, .08, .22, .85), (5, .06, .22, .85), (7, .08, 9, 9)]
def f(a):
    r, d, tau, v, om = a; c, w = A.data(r); c, w = c[:700], w[:700]; o = A.model(c, w[0], d, tau, v, om); g = lambda x, y: np.degrees(np.linalg.norm((Rot.from_quat(x.reshape(-1, 4))*Rot.from_quat(y.reshape(-1, 4)).inv()).as_rotvec(), axis=-1)).reshape(-1, 2)
    e, q = g(w[:, :, 3:], o[:, :, 3:]), g(w[:, :, 3:], c[:, :, 3:]); s = np.degrees(np.linalg.norm((Rot.from_quat(c[1:, :, 3:].reshape(-1, 4))*Rot.from_quat(c[:-1, :, 3:].reshape(-1, 4)).inv()).as_rotvec(), axis=-1)).reshape(-1, 2)*50
    k = lambda x: np.array([[x[i:i+25, h].mean() for i in range(0, 675, 25)] for h in (0, 1)]); m = lambda x: np.array([[x[i:i+25, h].max() for i in range(0, 675, 25)] for h in (0, 1)]); return k(e), k(q), m(s), k(g(o[:, :, 3:], c[:, :, 3:]))
if __name__ == "__main__":
    with Pool(12) as p: X = p.map(f, [(r, *v) for v in V for r in R], chunksize=2)
    n = len(R); P = lambda a: " ".join("%3.0f" % x for x in a); print(n, "runs; s        ", " ".join("%3.0f" % (i*.5) if i % 2 == 0 else "   " for i in range(27)))
    for h, s in ((1, "RIGHT"), (0, "LEFT")):
        print(s, "command speed max deg/s", P(np.median([x[2][h] for x in X[:n]], 0))); print("   robot behind command  ", P(np.median([x[1][h] for x in X[:n]], 0)))
        for i, v in enumerate(V): print("   model %d dead %3.0f lag %2.0f caps %.2f %.2f: behind command" % (i, 20*v[0], 1000*v[1], v[2], v[3]), P(np.median([x[3][h] for x in X[i*n:i*n+n]], 0)), "| rest error mean %.2f" % np.median([x[0][h].mean() for x in X[i*n:i*n+n]]))
