"""second_turn.py FIT.npz [START=165] [AHEAD=55] [HANDS=16]: the second turn alone.  The simulation takes the recorded state at control START, then the recorded commands with the block free for AHEAD controls.
Turn error against the goal at the end: robot, and the simulation with HANDS members of the fit.  If the simulation lags where the robot lagged, the commands and the start explain it and not the contact."""
import sys, os
from fit import *
o = dict(a.split("=") for a in sys.argv[2:]); K0, AH, NH = int(o.get("START", 165)), int(o.get("AHEAD", 55)), int(o.get("HANDS", 16)); XX = np.load(sys.argv[1])["X"]; XX = XX.mean(0)+2*(XX-XX.mean(0)); XX = XX[np.linspace(0, len(XX)-1, NH).astype(int)]
AT_ = tuple(range(10, AH+1, 5))


def g(a):
    r, i = a; x = flown(r)
    try: y = replay(x, case(XX[i]), ahead=AH, gap=10**6, at=AT_, first=K0, last=K0+1)["drift"][0]
    except Exception as e: return np.full((len(AT_), 2), np.nan)
    out = []
    for a_, d in zip(AT_, y):
        k = K0+a_; R = Rot.from_matrix(x["M"][k][:3, :3].astype(float)); X = np.tile(np.eye(4), (k+1, 1, 1)); X[:, :3, :3] = R.as_matrix(); X[:, :3, 3] = x["M"][k][:3, 3]; Z = X.copy(); Z[:, :3, :3] = (R*Rot.from_rotvec(d[3:], degrees=True)).as_matrix()
        out.append([ERR(X, k), ERR(Z, k)])
    return np.array(out)


def ERR(X, k): e = error(X)[k, 3:]; return float(np.linalg.norm(e))


if __name__ == "__main__":
    print("turn error (deg) against the goal at", " ".join("%.1f" % ((K0+a)/50) for a in AT_), "s: robot | simulation, median [share of hands over 25 deg at any time]")
    with Pool(int(os.environ.get("JOBS", 16))) as p:
        for q in ("fc_46000", "k6_20000", "k4_15000", "k8_22000", "v_42000"):
            for r in RUNS[q]:
                Y = np.stack(p.map(g, [(r, i) for i in range(NH)], chunksize=1)); R, Z = Y[0, :, 0], Y[:, :, 1]; print("%-9s %s" % (q, r), " ".join("%3.0f" % v for v in R), "|", " ".join("%3.0f" % v for v in np.nanmedian(Z, 0)), "[%3.0f %%]" % (100*np.mean(np.nanmax(Z, 1) > 25)), flush=True)
