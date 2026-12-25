"""pose_bias.py TAG: is part of the robot's turn error an error of the localizer?  A finger that pushes on the block must touch it.  Per control, the smallest move of the block (prior 3 mm, 6 deg)
that brings all pushing fingers to the same depth and no finger deeper; averaged over 0.3 s.  Checked on exam runs, where the true pose is known: once as they are and once with a known false turn of 8 deg."""
from tracks import *
import glob
SP, SR, SG = 3., np.radians(6.), .8   # prior of the move mm, rad; how well depth is known, mm


def moves(L, base, B=None):
    """B: false turn (rotation vector, rad, block axes) put on the pose; the table is moved to first order.  -> move (controls, 6): mm, rad in block axes"""
    n = len(L); out = np.zeros((n, 6)); cnt = np.zeros(n, int)
    for k in range(n):
        A, b = [], []
        for i in range(10):
            g, p, o, f = L[k, i, 0], L[k, i, 1:4], L[k, i, 4:7], L[k, i, 11:14]
            if not np.isfinite(g) or g > 8 or abs(o).max() < .5: continue
            if B is not None: g = g-o@np.cross(B, p)
            load = -(f@o)
            if load > .5 or g < base[i]-SG: A.append(np.r_[o, np.cross(p, o)]/SG); b.append((g-base[i])/SG); cnt[k] += 1
        if A: A, b = np.array(A), np.clip(np.array(b), -8, 8); out[k] = np.linalg.solve(A.T@A+np.diag(np.r_[np.full(3, SP**-2), np.full(3, SR**-2)]), A.T@b)
    c = np.ones(15)/15; return np.stack([np.convolve(out[:, j], c, "same") for j in range(6)], 1), cnt


def base(F):
    """depth of each finger while it pushes: median over the runs"""
    G = [[] for _ in range(10)]
    for f in F:
        L = np.load(f)["L"]
        for i in range(10): u = -(L[:, i, 11:14]*L[:, i, 4:7]).sum(1) > .5; G[i].append(L[u, i, 0])
    return np.array([np.nanmedian(np.concatenate(g)) if sum(map(len, g)) else 0 for g in G])


def one_run(a):
    f, b, B = a; z = np.load(f); M = z["M"].astype(float); L = z["L"].astype(float); mv, c = moves(L, b, B); E = Rot.from_matrix(M[:, :3, :3])
    if B is not None: E = E*Rot.from_rotvec(B)
    X = np.tile(np.eye(4), (len(M), 1, 1)); X[:, :3, 3] = M[:, :3, 3]; f = lambda R: (X.__setitem__((slice(None), slice(0, 3), slice(0, 3)), R.as_matrix()), np.degrees(np.linalg.norm(error(X)[:, 3:], axis=1)) if np.abs(error(X)[:, 3:]).max() < 3.2 else np.linalg.norm(error(X)[:, 3:], axis=1))[1]
    return f(E)[:N], f(E*Rot.from_rotvec(mv[:, 3:]))[:N], np.degrees(mv[:N, 3:]), c[:N]


if __name__ == "__main__":
    W = ((1.2, 2.4), (2.4, 3.6), (3.6, 4.6), (4.6, 6), (6, 8), (8, 10), (10, 11.4), (11.4, 13), (13, 14.2)); t = np.arange(N)/50+.02; tag = sys.argv[1]
    print("mean turn error deg before > after the move, share of the error the move explains is (before-after)/before; windows", W)
    with Pool(int(os.environ.get("JOBS", 8))) as p:
        for q in ("fc_46000", "k6_20000", "k8_22000", "v_42000"):
            R = [str(DATA/f"tracks/{r}.npz") for r in RUNS[q]]; S = sorted(glob.glob(str(DATA/f"tracks/{tag}_{q}__*.npz"))); g = np.random.default_rng(1)
            for n, F, B in (("robot", R, 0), ("exam", S, 0), ("exam, 8 deg false", S, 8)):
                b = base(F); V = [np.radians(B)*(lambda v: v/np.linalg.norm(v))(g.normal(size=3)) if B else None for _ in F]; Y = p.map(one_run, list(zip(F, [b]*len(F), V)), chunksize=1); w = lambda e, a, c: np.mean([np.nanmean(y[e][(t[:len(y[e])] >= a) & (t[:len(y[e])] < c)]) for y in Y])
                print("%-9s %-18s" % (q if n == "robot" else "", n), "  ".join("%4.1f>%4.1f" % (w(0, a, c), w(1, a, c)) for a, c in W), "| size of the move deg %.1f, fingers used %.1f" % (np.median(np.concatenate([np.linalg.norm(y[2], axis=1) for y in Y])), np.mean(np.concatenate([y[3] for y in Y]))), flush=True)
