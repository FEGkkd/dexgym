"""slide.py TAG...: how often does a touching finger slide on the block, robot against exam runs out/TAG?  Touching: skin within 1.5 mm at both ends of 0.1 s and pushed in; sliding: its contact point moves more than 3 mm along the block in 0.1 s.
JIT=mm,deg NAME=x: another picture noise on the exam's block, kept under another name."""
from tracks import *
import glob


def share(f):
    z = np.load(f); L, W = z["L"], z["W5"]; g = L[:, :, 0]; n = len(g); a = np.zeros((n, 10), bool); a[:n-5] = (g[:n-5] < 1.5) & (g[5:] < 1.5); a[:60] = False; a[690:] = False
    w = np.linalg.norm(W, axis=2); a &= np.isfinite(w); s = w > 3; b = np.minimum(np.abs(L[:, :, 1]), 99); return a.sum(0), (a & s).sum(0), np.array([(a & (w > x)).sum() for x in (1, 2, 3, 5, 8)])


if __name__ == "__main__":
    print("share of touching time a finger slides more than 1, 2, 3, 5, 8 mm in 0.1 s")
    with Pool(int(os.environ.get("JOBS", 8))) as p:
        for q in ("fc_46000", "k6_20000", "k8_22000", "v_42000"):
            G = {"robot": [str(DATA/f"tracks/{r}.npz") for r in RUNS[q]]}
            for t in sys.argv[1:]:
                F = sorted(glob.glob(str(DATA/f"out/{t}/main_{q}__*"))); J = [("sim", "%s%s_%s__%s" % (t, os.environ.get("NAME", ""), q, f.split("__")[1]), f) for f in F]; G[t] = [str(DATA/f"tracks/{x}.npz") for x in p.map(one, J, chunksize=1) if x]
            for t, F in G.items():
                R = p.map(share, F)
                if R: A = np.sum([r[0] for r in R], 0); print("%-9s %-8s %2d runs  %s   by finger (3 mm) %s" % (q if t == "robot" else "", t, len(F), " ".join("%3.0f%%" % x for x in 100*np.sum([r[2] for r in R], 0)/A.sum()), " ".join("%3.0f" % x for x in 100*np.sum([r[1] for r in R], 0)/np.maximum(A, 1))), flush=True)
