"""How well does the reference itself hold the object at each frame?  No learning, no simulation: contact geometry and a linear program.

Contacts are the points of the hand's collision geometry within --near mm of the object. For friction --mu and a total normal
force of at most --newton per carrying set, the margin is the largest disturbance, in every one of 12 directions (+-force along
and +-torque about the object's axes), that the contacts can hold in addition to the weight. Force counts in units of the weight,
torque in units of weight x 30 mm. Below 0 the weight alone cannot be held.
Written per clip frame for left hand, right hand and both, next to the engagement of each hand.

usage (host.sh, env.sh sourced with DEXGYM_CUBE1_TIME_STRETCH=1): hold_margin.py LIBRARY CLIP OUT.npz [--mu .4 --near 3 --newton 6 --step 4]
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation as R

from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference

ARM = .03  # m, turns torque into force units
EDGES = 8


def wrenches(normals, points, mu):
    """Columns of unit-normal-force cone edges: (6, contacts * EDGES)."""
    out = []
    for v, p in zip(normals, points):
        t = np.linalg.svd(v[None])[2][1:]
        for k in range(EDGES):
            a = 2 * np.pi * k / EDGES
            w = v + mu * (np.cos(a) * t[0] + np.sin(a) * t[1])
            out.append(np.r_[w, np.cross(p, w) / ARM])
    return np.array(out).T


def margin(cone, gravity, newton):
    """Largest t with: for every direction d, contacts can produce -(gravity + t d) with total normal force <= newton."""
    if cone.size == 0:
        return -1.
    best = np.inf
    n = cone.shape[1]
    for axis in range(6):
        for sign in (1., -1.):
            d = np.zeros(6); d[axis] = sign
            # variables: edge forces (n), t;  maximise t
            r = linprog(np.r_[np.zeros(n), -1.], A_eq=np.c_[cone, d], b_eq=-gravity, A_ub=np.r_[np.ones(n), 0.][None], b_ub=[newton],
                        bounds=[(0, None)] * n + [(None, None)], method="highs")
            if r.status != 0:
                return -1.
            best = min(best, r.x[-1])
    return best


def reference_states(ref, step):
    return [(f, ref.q_ref[f], ref.wrist_pose_ref[f], ref.object_pose_ref[f]) for f in range(0, ref.num_states, step)]


def trace_states(path, step):
    """States of a tested policy (gt_suite.py --traces or record_policy.py), at the control steps of the clip."""
    z = np.load(path)
    frame, q, wrist, pose = (z[k] for k in (("cursor", "q", "wrist", "object") if "cursor" in z else (
        "frame_index", "actual_finger_q", "actual_wrist_pose", "actual_object_pose")))
    keep = np.flatnonzero(np.r_[True, np.diff(frame) > 0])[::step]
    return [(int(frame[i]), q[i], wrist[i], pose[i]) for i in keep]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("library", type=Path); p.add_argument("clip"); p.add_argument("output", type=Path)
    p.add_argument("--trace", type=Path)
    p.add_argument("--mu", type=float, default=.4); p.add_argument("--near", type=float, default=3.)
    p.add_argument("--newton", type=float, default=6.); p.add_argument("--step", type=int, default=4)
    a = p.parse_args()
    _, model, ref, _ = open_reference(a.library, a.clip)
    layout, data = Layout(model), mujoco.MjData(model)
    side = np.asarray(layout.hand_side)
    hands = [[g for g in np.flatnonzero(side == h) if model.geom_contype[g] or model.geom_conaffinity[g]] for h in (0, 1)]
    objects = [int(g) for g in layout.object_geom_ids]
    weight = float(model.body_mass[layout.object_body_id]) * 9.81
    for o in objects:  # contacts are reported from --near mm on
        model.geom_margin[o] = a.near / 1000
    index = {g: h for h in (0, 1) for g in hands[h]}
    states = reference_states(ref, a.step) if a.trace is None else trace_states(a.trace, a.step)
    rows, count = [], []
    for f, q, wrist, pose in states:
        data.qpos[layout.finger_qpos] = q
        data.qpos[layout.wrist_qpos] = np.asarray(wrist)[:, [0, 1, 2, 6, 3, 4, 5]]
        data.qpos[layout.object_qpos] = np.asarray(pose)[[0, 1, 2, 6, 3, 4, 5]]
        mujoco.mj_fwdPosition(model, data)
        turn = R.from_quat(pose[3:]).inv()
        points, normals, links = ([], []), ([], []), (set(), set())
        for c in data.contact:
            for hand_geom, object_geom, sign in ((c.geom1, c.geom2, 1.), (c.geom2, c.geom1, -1.)):
                if object_geom in objects and hand_geom in index and c.dist * 1000 < a.near:
                    h = index[hand_geom]
                    points[h].append(turn.apply(c.pos - pose[:3])); normals[h].append(turn.apply(sign * c.frame[:3]))
                    links[h].add(int(model.geom_bodyid[hand_geom]))
        cones = [wrenches(normals[h], points[h], a.mu) if points[h] else np.zeros((6, 0)) for h in (0, 1)]
        count.append([len(l) for l in links])
        gravity = np.r_[turn.apply([0, 0, -1.]), 0, 0, 0]
        both = np.concatenate(cones, 1)
        rows.append([margin(c, gravity, a.newton / weight) for c in (*cones, both)])
    np.savez(a.output, frame=np.array([s[0] for s in states]), margin=np.array(rows), links=np.array(count), weight=weight, mu=a.mu)
    print("H done", a.output, len(rows))


if __name__ == "__main__":
    main()
