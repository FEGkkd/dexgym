"""tracks.py [GROUP...]: contact table of every run (hand.look at each control), robot and simulation treated alike: encoder angles plus the installed zero correction, nominal hand places plus the installed hand correction,
block pose smoothed the same way.  The simulated block first gets the picture noise of the localizer.  -> DATA/tracks/NAME.npz: L (controls, 10, 15), W3/W5 (controls, 10, 3) = how far the finger's material contact point moves along the block within 3 / 5 controls (block axes, mm)."""
from hand import *
import os
from multiprocessing import Pool
from scipy.signal import savgol_filter
JIT = tuple(float(x) for x in os.environ.get('JIT', '.35,.8').split(','))   # picture to picture noise of the localizer, mm and deg per axis (turns.py: what is faster than 0.1 s)


def smooth(M):
    p, q = M[:, :3, 3], Rot.from_matrix(M[:, :3, :3]).as_quat()
    for i in range(1, len(q)): q[i] *= np.sign((q[i]*q[i-1]).sum()) or 1
    q = savgol_filter(q, 9, 2, axis=0); O = np.tile(np.eye(4), (len(M), 1, 1)); O[:, :3, 3] = savgol_filter(p, 9, 2, axis=0); O[:, :3, :3] = Rot.from_quat(q/np.linalg.norm(q, axis=1)[:, None]).as_matrix(); return O


def track(arm, fing, cmd, M, lag=1):
    """lag: controls between the state and the command whose torque it shows (readings are taken before the command of the same control)."""
    n = len(M); L = np.full((n, 10, 15), np.nan); W = {k: np.full((n, 10, 3), np.nan) for k in (3, 5)}
    for k in range(n): L[k] = look(arm[k], fing[k], M[k], tau=KP*(cmd[max(k-lag, 0)]-fing[k]+ZERO))
    for s in W:
        for k in range(n-s):
            t = [i for i in range(10) if L[k, i, 0] < 5]
            if not t: continue
            d.qpos[QA] = arm[k+s]; d.qpos[QH] = fing[k+s]; mj.mj_kinematics(m, d); X = W4@M[k+s]
            for i in t:
                g = int(L[k, i, 10]); a = d.geom_xpos[g]+OFF[i//5]/1000+d.geom_xmat[g].reshape(3, 3)@(L[k, i, 7:10]/1000); W[s][k, i] = 1000*(X[:3, :3].T@(a-X[:3, 3]))-L[k, i, 1:4]
    return L.astype(np.float32), W[3].astype(np.float32), W[5].astype(np.float32)


def one(a):
    kind, name, *r = a; out = DATA/f"tracks/{name}.npz"
    if out.exists(): return name
    if kind == "robot": x = robot(name); arm, q, cmd, M = x["arm"], x["q"], x["cmd"], smooth(interpolate(x["T"], x["X"], x["t"]))   # the block at the moment the joints were read
    else:
        f = Path(r[0]); H = np.load(f/"hands.npz")["hands"]; A = np.load(f/"arms.npy"); T = np.load(f/"truth.npy"); n = len(T)
        if n < N: return None
        k0 = np.linspace(0, len(A)-1, n+1).astype(int)[1:]; arm, q = A[k0, 14:28], H[:, 40:80]; cmd = np.r_[H[1:, :40], H[-1:, :40]]; M = np.tile(np.eye(4), (n, 1, 1)); M[:, :3, :3] = Rot.from_quat(T[:, 57:61]).as_matrix(); M[:, :3, 3] = T[:, 54:57]; M = M@equal(M[8])
        g = np.random.default_rng(int(name.split("__")[1])); M = M.copy(); M[:, :3, 3] += g.normal(0, JIT[0]/1000, (n, 3)); M[:, :3, :3] = M[:, :3, :3]@Rot.from_rotvec(np.radians(g.normal(0, JIT[1], (n, 3)))).as_matrix(); M = smooth(M)
    L, a3, a5 = track(arm, q+ZERO, cmd, M); np.savez_compressed(out, L=L, W3=a3, W5=a5, q=q.astype(np.float32), cmd=cmd.astype(np.float32), M=M.astype(np.float32)); return name


if __name__ == "__main__":
    J_ = [("robot", r) for p in ("fc_46000", "v_42000", "k6_20000", "k8_22000", "k8_failed") for r in RUNS[p]]
    for p in ("fc_46000", "k8_22000", "k6_20000", "v_42000"):
        for g in sys.argv[1:] or ["main"]: J_ += [("sim", "%s_%s__%s" % (p, g, f.split("__")[1]), f) for f in sorted(glob.glob(str(DATA/f"exam/{p}/{g}_{p}__*")))[:24]]
    with Pool(int(os.environ.get("JOBS", 8))) as p: R = p.map(one, J_, chunksize=1)
    print(len(R), "runs,", sum(r is None for r in R), "simulated ones lost the block")
