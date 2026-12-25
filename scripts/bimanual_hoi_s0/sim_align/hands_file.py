"""hands_file.py FIT.npz OUT_hands.npz [STICK=0.6] [WIDE=2]: the fitted ensemble as a hands file for the two-arm exam (exam_cases.py).
What the short replays do not fit (hardness of the skin, slips) is drawn from the exam hands msx.
STICK: the drag of a touching finger is spread evenly over 0 to this many N, because it changed from day to day (0 fits the four runs of 2026-12-24, 0.3 to 0.6 N
those of 2026-12-25).  WIDE: factor on the spread of the ensemble, which only knows the days it was fitted on."""
import sys
from fit import *


def write(X, out, n=48, mu_max=.5):
    h = dict(np.load(DATA/"c/msx_hands.npz")); g = np.random.default_rng(3); i = g.integers(0, len(h["hard"]), n); X = X[np.linspace(0, len(X)-1, n).astype(int)]; o = {k: h[k][i] for k in ("hard", "srate", "sleft", "slong", "dead", "lag")}; C_ = [case(x) for x in X]; M = Hands().M
    o |= dict(zero=np.stack([c["zero"] for c in C_])-np.array(M["zero_deg"]), offset=np.stack([c["arm_mm"] for c in C_])-np.array([[.15, 1.4, 2.15], [-.15, -1.4, -2.15]]), turn_fit=np.stack([c["turn"] for c in C_]), strength=np.stack([c["strength"][::4] for c in C_]), mu=np.minimum(np.stack([c["mu"] for c in C_]), mu_max),
              closer=np.array([c["glove"] for c in C_]), lag_s=np.array([c["lag"] for c in C_]), kfr=np.stack([(c["hfric"]/np.maximum(M["friction_deg"], .6)).mean() for c in C_]), soft=np.array([c["soft"] for c in C_]), tors=np.array([c["tors"][0] for c in C_]), roll=np.array([c["tors"][1] for c in C_]), stick=np.array([c["stick"] for c in C_])); np.savez(out, **o); return o


if __name__ == "__main__":
    X = np.load(sys.argv[1])["X"]; top, wide = (float(a) for a in (sys.argv[3:]+["0.6", "2"][len(sys.argv)-3:])); X = X.mean(0)+wide*(X-X.mean(0)); X = np.c_[X[:, :78], np.zeros(len(X))]
    X = X[np.linspace(0, len(X)-1, 48).astype(int)]; X[:, 78] = top*((.5+.618034*np.arange(48)) % 1); o = write(X, sys.argv[2], 48); np.set_printoptions(precision=2, suppress=True, linewidth=200); b = np.load(DATA/"c/msx_hands.npz")
    print("zero minus msx (deg)\n", (o["zero"].mean(0)-b["zero"].mean(0)).reshape(10, 4), "\noffset", o["offset"].mean(0).ravel(), "was", b["offset"].mean(0).ravel(), "\nturn", o["turn_fit"].mean(0).ravel(), "\nstrength", o["strength"].mean(0), "was", b["strength"].mean(0), "\nmu", o["mu"].mean(0), "was", b["mu"].mean(0), "\nthickness %.2f was %.2f, delay %.4f, dry %.2f was %.2f, soft %.4f was %.4f, spin %.4f was %.4f, roll %.4f, stick %.3f" % (o["closer"].mean(), b["closer"].mean(), o["lag_s"].mean(), o["kfr"].mean(), b["kfr"].mean(), o["soft"].mean(), b["soft"].mean(), o["tors"].mean(), b["tors"].mean(), o["roll"].mean(), o["stick"].mean()))
