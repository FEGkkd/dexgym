"""touch.py BUNDLE.npz ROLES.npy RUN_DIR...: do the fingers of the working hands stand on the block's faces, only on its edges, or off it?  From recorded two-arm tries, true angles and poses.
Touching: finger surface within 2.5 mm of the block (the gloves of these hands add 1.4 to 2.1 mm).  Edge: the closest point of the block is within 2 mm of one of its edges.
usage (training machine, LAB_HOME set): touch.py BUNDLE ROLES RUN_DIR..."""
import glob, os, sys
from multiprocessing import Pool

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

W = np.load(sys.argv[1])["world_from_reference"].astype(float); role = np.load(sys.argv[2])[:, 0] > .5
m = mj.MjModel.from_xml_path(os.environ["LAB_HOME"] + "/dexgym/tools/s0_sim2sim_lab_20261218/lab.xml"); d = mj.MjData(m)
at = [m.joint(f"Joint{j}_{s}").qposadr[0] for s in "LR" for j in range(1, 8)]
hand = [m.joint(i).qposadr[0] for i in range(m.njnt) if m.joint(i).name[:2] in ("l_", "r_")]
free = m.joint("cube1_free"); cq = free.qposadr[0]; box = m.geom("cube1_collision").id; half = np.array([49.95, 49.95, 99.87]) / 2; m.geom_size[box] = half / 1000
F = [[[g for g in range(m.ngeom) if m.geom(g).name.startswith(f"{s}_finger{k}_") and m.geom_contype[g]] for k in range(1, 6)] for s in "lr"]
mat = lambda p, q: np.block([[(q if isinstance(q, np.ndarray) and q.shape == (3, 3) else R.from_quat(q).as_matrix()), np.asarray(p, float)[:, None]], [np.zeros((1, 3)), 1]])


def one(run):
    """(times, 2, 5): distance in mm and margin to the closest edge in mm; NaN where the hand does not hold the block."""
    t = np.load(run + "/truth.npy"); arms = np.load(run + "/arms.npy")[4::5, 14:28]; n = min(len(t), len(arms)); T = np.arange(50, 2010, 14)
    out = np.full((len(T), 2, 5, 2), np.nan)
    for a, i in enumerate(T):
        if i >= n: break
        d.qpos[at], d.qpos[hand] = arms[i], t[i, :40]; mj.mj_kinematics(m, d); block = W @ mat(t[i, 54:57], t[i, 57:61])
        for h, s in enumerate("lr"):
            if not role[min(int(t[i, 61]), len(role) - 1), h]: continue
            b = m.body(s + "_wrist").id; true = W @ mat(t[i, 40 + 7 * h:43 + 7 * h], t[i, 43 + 7 * h:47 + 7 * h])
            B = mat(d.xpos[b], d.xmat[b].reshape(3, 3).copy()) @ np.linalg.inv(true) @ block      # the block as this hand sees it, at the arm's drawn place
            d.geom_xpos[box] = B[:3, 3]; d.geom_xmat[box] = B[:3, :3].ravel()
            for k, G in enumerate(F[h]):
                best, p = 9., None
                for g in G:
                    ft = np.zeros(6); x = mj.mj_geomDistance(m, d, g, box, .05, ft)
                    if x < best: best, p = x, 1000 * (B[:3, :3].T @ (ft[3:] - B[:3, 3]))
                out[a, h, k] = 1000 * best, np.sort(half - np.abs(p))[1]
    return out


if __name__ == "__main__":
    for D in sys.argv[3:]:
        with Pool(4) as pool: X = np.stack(pool.map(one, sorted(glob.glob(D + "/h*"))[:24]))
        T = np.arange(50, 2010, 14); print(D.rstrip("/").split("/")[-1], len(X), "tries")
        for name, h, lo, hi in (("left alone", 0, 0, 658), ("left, both", 0, 658, 1211), ("right, both", 1, 658, 1211), ("right alone", 1, 1211, 1800), ("right alone, fast turn", 1, 1430, 1660), ("right alone, end", 1, 1800, 2012)):
            x = X[:, (T >= lo) & (T < hi), h].reshape(-1, 5, 2); x = x[np.isfinite(x[:, 0, 0])]
            if not len(x): continue
            on = x[..., 0] < 2.5; edge = on & (x[..., 1] < 2.)
            print(f"   {name:23s} from the edge {np.median(x[..., 1][on]):.1f} mm (median) | fingers touching {on.sum(1).mean():.2f}, on a face {(on & ~edge).sum(1).mean():.2f} | under 3 on a face {100 * ((on & ~edge).sum(1) < 3).mean():3.0f} % of the time | per finger face/edge/off %",
                  " ".join(f"{n} {100 * (on & ~edge)[:, k].mean():.0f}/{100 * edge[:, k].mean():.0f}/{100 * (~on)[:, k].mean():.0f}" for k, n in enumerate(("thumb", "index", "middle", "ring", "little"))), flush=True)
