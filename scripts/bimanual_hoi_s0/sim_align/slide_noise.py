"""slide_noise.py TAG...: slide.py with the localizer's own wander added to the exam runs.  In the first 0.8 s the commands hardly move (1 to 3 deg/s), yet on the robot the contact points
already move more than 3 mm in 0.1 s in 15 to 41 % of the time: that is measuring error.  Those displacements are added, at random, to the ones of the exam runs."""
from tracks import *
import glob


def table(f):
    z = np.load(f); g = z["L"][:, :, 0]; n = len(g); a = np.zeros((n, 10), bool); a[:n-5] = (g[:n-5] < 1.5) & (g[5:] < 1.5); a &= np.isfinite(z["W5"]).all(2); return a, z["W5"]


if __name__ == "__main__":
    g = np.random.default_rng(0); R = {q: [table(DATA/f"tracks/{r}.npz") for r in RUNS[q]] for q in ("fc_46000", "k6_20000", "k8_22000", "v_42000")}; still = np.concatenate([w[5:35][a[5:35]] for q in R for a, w in R[q]])
    print("still phase: %d displacements, %.0f %% above 3 mm, median %.1f mm" % (len(still), 100*(np.linalg.norm(still, axis=1) > 3).mean(), np.median(np.linalg.norm(still, axis=1))))
    for q in R:
        f = lambda T, noise: 100*np.mean(np.concatenate([np.linalg.norm(w[60:690][a[60:690]]+(still[g.integers(0, len(still), a[60:690].sum())] if noise else 0), axis=1) > 3 for a, w in T])); o = ["robot %.0f %%" % f(R[q], 0)]
        for t in sys.argv[1:]:
            T = [table(x) for x in sorted(glob.glob(str(DATA/f"tracks/{t}_{q}__*.npz")))]
            if T: o.append("%s %.0f %%, with wander %.0f %%" % (t, f(T, 0), f(T, 1)))
        print("%-9s %s" % (q, " | ".join(o)))
