"""compare.py TAG...: runs of the two-arm exam (out/TAG, or EXAM = the exam as it was) against the robot runs of the same policy: kept, clean (< 30 deg), turn error per window, stand-still share, hidden lag of the second and third turn."""
from common import *
from tracks import smooth
from multiprocessing import Pool
W = ((3.6, 4.6), (4.6, 6), (6, 8), (8, 10), (10, 11.4), (11.4, 13), (13, 14.2)); t = np.arange(N)/50+.02; rg = np.random.default_rng(0)
rate = lambda M: np.r_[(Rot.from_matrix(M[:-5, :3, :3]).inv()*Rot.from_matrix(M[5:, :3, :3])).as_rotvec(degrees=True)[:, 2]/.1, np.zeros(5)]; G = rate(np.linalg.inv(IREF)[goal(np.arange(N))])


def load(f):
    T = np.load(f); n = len(T)
    if n < 15: return None
    M = np.tile(np.eye(4), (n, 1, 1)); M[:, :3, :3] = Rot.from_quat(T[:, 57:61]).as_matrix(); M[:, :3, 3] = T[:, 54:57]; M = M@equal(M[8]); g = np.random.default_rng(n); V = M.copy(); V[:, :3, :3] = V[:, :3, :3]@Rot.from_rotvec(np.radians(g.normal(0, .8, (n, 3)))).as_matrix(); return dict(e=error(M), w=rate(smooth(V)) if n > 20 else np.zeros(n), n=n, kept=n >= N, name=str(f))


def table(rows):
    K = [r for r in rows if r["kept"]]; a = np.array([np.linalg.norm(r["e"][:N, 3:], axis=1) for r in K]); ok = lambda x, u: x[:, u] if len(K) else np.zeros((0, 1)); o = []
    if not K: return "none kept of %d" % len(rows)
    for s, e in W: u = (t >= s) & (t < e); o.append("%4.1f %3.0f%%" % (np.median(a[:, u]), 100*np.mean([(np.sign(G[u].sum())*r["w"][:N][u] < .25*np.abs(G[u]).mean()).mean() for r in K])))
    c = (a[:, (t > 2)].max(1) < 30).sum(); z = np.stack([r["e"][:N, 5] for r in K]); f = lambda s, e: np.median(z[:, (t >= s) & (t < e)])
    return "kept %2d/%2d clean %2d | %s | lag about the long axis 4.2-4.8 s %5.1f, 10-13 s %5.1f" % (len(K), len(rows), c, "  ".join(o), -f(4.2, 4.8), f(10, 13))


if __name__ == "__main__":
    print("median turn error deg, share of time the block stands still, per window", " ".join("%g-%g" % w for w in W)); tags = sys.argv[1:]
    with Pool(8) as p:
        for q in ("fc_46000", "k6_20000", "k8_22000", "v_42000", "s_39000", "x_41000"):
            R = [robot(r) for r in RUNS.get(q, [])]
            if R: print("%-9s robot      %s" % (q, table([dict(e=x["e"], w=rate(smooth(x["M"])), n=x["n"], kept=x["n"] >= N) for x in R])))
            for g in tags:
                f = sorted(glob.glob(str(DATA/(f"exam/{q}/main_{q}__*/truth.npy" if g == "EXAM" else f"out/{g}/*_{q}__*/truth.npy")))); X = [x for x in p.map(load, f) if x]
                if X: print("%-9s %-10s %s" % ("", g, table(X)))
