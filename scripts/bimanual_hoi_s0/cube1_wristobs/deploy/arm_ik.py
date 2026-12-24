"""Test helper: arm joints that put both wrists at given poses of the reference frame (damped least squares on pose_core's kinematics)."""
import numpy as np
import pose_core as C


def solve(g, wrists, seed, steps=60):
    q = np.array(seed, float)
    for s in range(2):
        goal = C.inv(g.reference_base[s])@C.mat(wrists[s]); x = q[7*s:7*s+7]
        def err(v): T = g.base_wrist(s, v); return np.r_[goal[:3, 3]-T[:3, 3], .3*C.between(C.quat(T[:3, :3]), C.quat(goal[:3, :3]))]
        for _ in range(steps):
            e = err(x)
            if np.abs(e).max() < 1e-7: break
            J = np.stack([(err(x+1e-5*np.eye(7)[k])-e)/1e-5 for k in range(7)], 1); d = -np.linalg.solve(J.T@J+1e-5*np.eye(7), J.T@e); x = x+d*min(1, .3/np.abs(d).max())
        q[7*s:7*s+7] = x
    return q
