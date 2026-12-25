"""rank.py TAG...: do the exam hands put the policies in the robot's order?  Per tag: runs that kept the block and never were more than 30 deg off after 2 s (the measure of set5.py), and runs that kept the block; the robot by both measures."""
from compare import *
ROBOT = dict(fc_46000=(6, 6), k6_20000=(3, 4), k8_22000=(7, 9), v_42000=(6, 7), s_39000=(0, 5), x_41000=(0, 2))   # full runs; 39000 lost the block after 9.5 s, 41000 in the second turn


def one(f):
    r = load(f); return None if r is None else (r["kept"], r["kept"] and np.linalg.norm(r["e"][:N][t >= 2][:, 3:], axis=1).max() < 30, r["n"]/50)


if __name__ == "__main__":
    with Pool(8) as p:
        print("%-9s %-24s %s" % ("", "robot", "  ".join("%-24s" % g for g in sys.argv[1:])))
        for q, (a, b) in ROBOT.items():
            o = []
            for g in sys.argv[1:]:
                X = [x for x in p.map(one, sorted(glob.glob(str(DATA/(f"exam/{q}/main_{q}__*/truth.npy" if g == "EXAM" else f"out/{g}/*_{q}__*/truth.npy"))))) if x]; o.append("%-24s" % ("%3.0f%% of %2d (kept %3.0f%%)" % (100*np.mean([x[1] for x in X]), len(X), 100*np.mean([x[0] for x in X])) if X else "-"))
            c = sum(x["n"] >= N and np.linalg.norm(x["e"][:N][t >= 2][:, 3:], axis=1).max() < 30 for x in (robot(r) for r in RUNS.get(q, []))); print("%-9s %-24s %s" % (q, "%d of %d (kept %d of %d)" % (c, b, a, b), "  ".join(o)))
