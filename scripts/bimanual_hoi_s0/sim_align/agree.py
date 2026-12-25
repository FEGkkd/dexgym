"""agree.py TAG...: how well does an exam predict the robot runs?  Each run ends in one of three ways: block lost, kept but once more than 30 deg off after 2 s, kept within 30 deg.  Per tag: log10 of the probability of the robot's
results if the exam's shares were the truth (half a run added to each way), summed over the policies; closer to 0 is better.  'same': the value a perfect exam with as many runs would get on average.  A difference of 1 is a factor of 10."""
from rank import *
from math import lgamma, log


def shares(F): X = [x for x in F if x]; a = sum(x[1] for x in X); b = sum(x[0] for x in X); return np.array([len(X)-b, b-a, a])
def logp(c, s): p = (s+.5)/(s.sum()+1.5); return (lgamma(c.sum()+1)+sum(k*log(q)-lgamma(k+1) for k, q in zip(c, p)))/log(10)


if __name__ == "__main__":
    B = {q: np.array([b-a, a-sum(x["n"] >= N and np.linalg.norm(x["e"][:N][t >= 2][:, 3:], axis=1).max() < 30 for x in (robot(r) for r in RUNS.get(q, []))), 0]) for q, (a, b) in ROBOT.items()}
    for q in B: B[q][2] = ROBOT[q][1]-B[q][:2].sum()
    g = np.random.default_rng(0); print("%-10s" % "", "  ".join("%-18s" % q for q in B), " sum   same"); print("%-10s" % "robot", "  ".join("%-18s" % "/".join(map(str, c)) for c in B.values()), " lost / over 30 / within 30")
    with Pool(8) as p:
        for tag in sys.argv[1:]:
            o, tot, ref = [], 0., 0.
            for q, c in B.items():
                s = shares(p.map(one, sorted(glob.glob(str(DATA/(f"exam/{q}/main_{q}__*/truth.npy" if tag == "EXAM" else f"out/{tag}/*_{q}__*/truth.npy"))))))
                if not s.sum(): o.append("-"); tot = np.nan; continue
                v = logp(c, s); tot += v; e = (s+.5)/(s.sum()+1.5); ref += np.mean([logp(g.multinomial(c.sum(), e), g.multinomial(s.sum(), e)) for _ in range(200)]); o.append("%s %.1f" % ("/".join(map(str, s)), v))
            print("%-10s" % tag, "  ".join("%-18s" % x for x in o), "%5.1f %5.1f" % (tot, ref), flush=True)
