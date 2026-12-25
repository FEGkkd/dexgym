"""fit.py OUT.npz ROUNDS [MEMBERS=96]: which hands (zero angles, place and turn on the arm, strength, friction, thickness, delay, dry friction, pad softness) make the short replays of the robot runs right?
Least squares on an ensemble (Gauss-Newton with the slopes read off the ensemble).  Data: block after 0.2 s of freedom, and the finger angles while the block is led along its record.  Half of the runs are kept out."""
from replay import *
from multiprocessing import Pool
TRAIN = [r for p in ("fc_46000", "v_42000", "k6_20000", "k8_22000") for r in RUNS[p][:2]]; TEST = [r for p in ("fc_46000", "v_42000", "k6_20000", "k8_22000") for r in RUNS[p][2:4]]
if os.environ.get("ONLY"): a, b = os.environ["ONLY"].split(":"); TRAIN = [r for p in a.split(",") for r in RUNS[p][:int(b)]]; TEST = [r for p in a.split(",") for r in RUNS[p][int(b):int(b)+2]]   # "v_42000:4": hands of one day (v_42000 flew on 2026-12-24, the others on the 25th)
SD0 = np.r_[np.full(40, 1.5), np.full(6, 1.5), np.full(6, 1.), np.full(10, .2), np.full(10, .15), .5, .01, .3, .4, .7, .7, float(os.environ.get('STICK', 0))]   # deg, mm, deg, log, log, mm, s, log, log, log, log, N
NAMES = [f"zero {f} {j}" for f in FINGERS for j in range(4)]+[f"place {s}{a}" for s in "LR" for a in "xyz"]+[f"turn {s}{a}" for s in "LR" for a in "xyz"]+[f"strength {f}" for f in FINGERS]+[f"friction {f}" for f in FINGERS]+["glove", "lag", "dry", "soft", "spin", "roll", "stick"]
LAG = float(os.environ.get('LAG', .005))   # s on top of the drive's own delay; .005 = 32 ms from command to motion, as measured on the robot with the fingers in the air (lag.py); the exam hands had .035
MU = (.25, .5)   # chris: measured 0.3 to 0.5 with the gloves on; never more, however well it would fit
SDY = (4., 7., 3.)   # mm, deg, deg of finger: what the localizer alone does to these numbers, doubled because neighbours in time are not independent


def case(x):
    c = Hands().case(None); s = np.split(np.r_[x, np.zeros(79-len(x))], [40, 46, 52, 62, 72]); g = s[5]   # older files have no stick
    return dict(c, zero=c["zero"]+s[0], arm_mm=c["arm_mm"]+s[1].reshape(2, 3), turn=s[2].reshape(2, 3), strength=c["strength"]*np.repeat(np.exp(s[3]), 4), mu=(.42*np.exp(s[4])).clip(*MU), glove=max(c["glove"]+g[0], .1), lag=max(c["lag"]+g[1], 0), hfric=c["hfric"]*np.exp(g[2]), soft=c["soft"]*np.exp(g[3]), tors=(.004*np.exp(np.clip(g[4], -3, 1)), .002*np.exp(np.clip(g[5], -3, 1.4))), stick=max(g[6], 0))


W2 = float(os.environ.get("W2", 1))   # weight of the second turn (3.6 to 4.6 s)
LONG = bool(os.environ.get("LONG")); NC = 52 if LONG else 46   # LONG=1: also the block after 0.5 s of freedom, counted with 10 mm and 15 deg


def look1(a):
    x, r = a; r = REC[r]; o = replay(r, case(x), ahead=25 if LONG else 10, at=(10, 25) if LONG else (10,)); k = o["k"]; q = np.degrees(o["q"][k]-r["q"][k+1]); return np.concatenate([o["drift"][:, 0, :3]/SDY[0], o["drift"][:, 0, 3:]/SDY[1], q/SDY[2]]+([o["drift"][:, 1, :3]/10, o["drift"][:, 1, 3:]/15] if LONG else []), 1).astype(np.float32)   # releases, NC


REC = {r: flown(r) for r in TRAIN+TEST}
WIN = (0, 12), (12, 17), (17, 24), (24, 44), (44, 51), (51, 63)
def score(y): d = y[..., :62, :]; return "rms mm %.2f deg %.2f finger %.2f | deg by window %s" % (np.sqrt((d[..., :3]**2).sum(-1).mean())*SDY[0], np.sqrt((d[..., 3:6]**2).sum(-1).mean())*SDY[1], np.sqrt((d[..., 6:46]**2).mean())*SDY[2], " ".join("%.1f" % (SDY[1]*np.sqrt((d[..., a:b, 3:6]**2).sum(-1).mean())) for a, b in WIN))+(" | after 0.5 s, single ones at most 45: "+" ".join("%.1f" % np.sqrt(np.minimum((np.nan_to_num(d[..., a:b, 49:52], nan=9)**2).sum(-1)*225, 45**2).mean()) for a, b in WIN) if LONG else "")


if __name__ == "__main__":
    out, rounds, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 96; g = np.random.default_rng(0); mean, sd = np.zeros(len(SD0)), SD0.copy(); mean[73], sd[73] = LAG-.035, .004; 
    mean[78] = sd[78]   # STICK: guess and spread (N) of what a finger resists sliding with beyond friction x normal force; 0 leaves it out
    if os.environ.get('START'): z = np.load(os.environ['START'])['mean']; keep = np.r_[np.arange(62), 72:78] if not os.environ.get('FULL') else np.arange(78); mean[keep] = z[keep]; sd[:62] *= .7   # FULL=1: friction from there too
    for a in filter(None, os.environ.get("OFF", "").split(",")): i = NAMES.index(a); mean[i], sd[i] = -5., 0.   # OFF=roll,spin: leaves the resistance of the pads out (0.1 and 0.2 mm remain)
    X = mean+g.normal(size=(n, len(SD0)))*sd; 
    with Pool(int(os.environ.get("JOBS", 14))) as p:
        run = lambda X, R: np.stack(p.map(look1, [(x, r) for x in X for r in R], chunksize=1)).reshape(len(X), len(R), -1, NC)
        y = run(mean[None], TRAIN+TEST)[0]; print("start  train", score(y[:len(TRAIN)]), "\n       kept out", score(y[len(TRAIN):]), flush=True)
        for t in range(rounds):
            Y = run(X, TRAIN); Y = np.clip(np.nan_to_num(Y, nan=3., posinf=3., neginf=-3.), -3, 3); Y[:, :, 12:17] *= W2; Y = Y.reshape(n, -1); a, A, B = Y.mean(0), X-X.mean(0), Y-Y.mean(0); f = rounds   # every round takes in 1/rounds of the data
            K = np.linalg.inv((n-1)*np.eye(n)+B@B.T/f); W = K@B/f; D = -(Y+g.normal(size=Y.shape)*np.sqrt(f)); X = X+(D@W.T)@A; mean = X.mean(0)
            y = run(mean[None], TRAIN+TEST)[0]; print("round", t+1, "train", score(y[:len(TRAIN)]), "\n       kept out", score(y[len(TRAIN):]), flush=True); np.savez(out, X=X, mean=mean, y=y)
    o = np.argsort(-np.abs(mean/SD0)); print("\n".join("%-20s %7.3f ± %.3f" % (NAMES[i], mean[i], X[:, i].std()) for i in o[:30]))
