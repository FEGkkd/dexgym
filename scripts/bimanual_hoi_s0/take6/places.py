"""Where should the whole task stand in front of the robot?  The real arm controller (joint limits, coupled J6/J7, elbow search, speed cap) follows the wrist commands of recorded two-arm tries
at every place, arms = delay + lag, no contact physics.  Through twoarm.sh: REF=… ARCH=B bash twoarm.sh places BUNDLE.npz 'TRY_DIR,TRY_DIR' WORKERS '[[yaw, dx, dy, dz], …]' [speed cap %]
One line per place and try: refused controller ticks, room to the joint limits (deg), how far the wrists are from the command, share of the time an arm joint moves at its speed limit,
contacts of the arms with the desk or each other, height of the lowest hand part above the desk, and how the camera has the
block: distance, largest angle off its axis (it sees 35 deg sideways, 21 up and down), share of the block's surface points it sees (5 % and 50 % of the time; at most half)."""
import json, multiprocessing as mp, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ["LAB_CAND_DIR"])
from lab_cand import *

FIT, S = np.array([.008] * 4 + [.018] * 3 + [.008] * 4 + [.027] * 3), {}   # extra delay of the arm joints, as in ../cube1_wristobs/deploy/place.py


def lab():
    if "L" not in S:
        import importlib.util as iu
        x = iu.spec_from_file_location("export_bag", rp.TELEOP / "test/replay/export_bag.py"); export = iu.module_from_spec(x); x.loader.exec_module(export)
        keep = rp.field_profile

        def profile(out, overlays):
            r = keep(out, overlays); r.update({"arm.analytic_sdk_velocity_ratio": S["vel"], "arm.max_command_rate_rad_sec": np.radians(1.8 * S["vel"] * .9)}); out.write_text(export.configuration(r)); return r
        rp.field_profile = profile; S["L"] = Lab(Path(f"/DATA/dexgym/take6/tmp/place/{os.getpid()}"))
    return S["L"]


def one(job):
    x, d = job; began = time.time(); L = lab(); L.start(); p, m, D = L.p, L.p.m, L.p.d; w = S["z"]["wrist_ref"]; W = L.world(w[0], x[0], x[1:])
    C, T = np.load(d + "/path.npy")[:, 1:15].reshape(-1, 2, 7), np.load(d + "/truth.npy"); hand = [m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in p.hand_act]; A = rp.DIAG.index("accepted")
    home, hR = [h.copy() for h in L.hw], [Rot.from_matrix(h[:3, :3]) for h in L.hw]; T0 = [W @ mat(w[0, s]) for s in range(2)]
    nd = np.round((np.array(p.delay) + FIT) / TICK).astype(int); al = np.where(p.filt > 0, 1 - np.exp(-TICK / np.maximum(p.filt, 1e-12)), 1.)
    q = np.array(p.home_arm, float); hist = [q.copy()] * (nd.max() + 1); f = [None, None]; ok = []

    def tick(X):
        nonlocal q
        if f[0] is None: f[0], f[1] = np.stack([a[:3, 3] for a in X]), [a[:3, :3] for a in X]
        f[0] = f[0] + L.ap * (np.stack([a[:3, 3] for a in X]) - f[0])
        for s in range(2): f[1][s] = X[s][:3, :3] if L.ar >= 1 else Slerp([0, 1], Rot.from_matrix(np.stack([f[1][s], X[s][:3, :3]])))(L.ar).as_matrix()
        cmd, dg, _ = L.br.step(q, np.stack([(inv(L.Wb[s]) @ tf(f[0][s], f[1][s]) @ L.w2t[s])[:3] for s in range(2)]), TICK)
        hist.append(np.array(cmd)); ok.append(bool((dg[:, A] > .5).all())); q = q + al * (np.array([hist[-1 - n][j] for j, n in enumerate(nd)]) - q)

    way = [Slerp([0, 1], Rot.concatenate([hR[s], Rot.from_matrix(T0[s][:3, :3])])) for s in range(2)]
    for k in range(1375):
        u = rp.min_jerk(min(1., (k + 1) / 1000)); tick([tf((1 - u) * home[s][:3, 3] + u * T0[s][:3, 3], way[s](u).as_matrix()) for s in range(2)])
    pre, Q, E, cam = len(ok), [], [], []; eye, low = m.camera("d435_rgb").id, []; L.bad = {}; at = D.cam_xpos[eye].copy(); side = D.cam_xmat[eye].reshape(3, 3).copy()
    hit, skin = np.zeros(1, np.int32), np.array([np.insert(np.array([a, b]) * .8, i, c) for i in range(3) for c in (-1, 1) for a in (-1, 0, 1) for b in (-1, 0, 1)]) * m.geom_size[L.cg[0]]
    for k in range(min(len(C), len(T))):
        X = [W @ mat(C[k, s]) for s in range(2)]
        for _ in range(5): tick(X)
        Q.append(hist[-1]); D.qpos[p.arm_qpos] = q; D.qpos[hand] = T[k, :40]; mj.mj_kinematics(m, D)
        E.append([v for s, b in enumerate(p.poses(p.wrist_ids)) for v in err(b, X[s])])
        if k % 25 == 0:
            B = W @ mat(T[k, 54:61]); L.setcube(B); L.odd(); v = side.T @ (B[:3, 3] - at); seen = 0; low.append(D.geom_xpos[L.hand, 2].min() - .74)
            for y in skin @ B[:3, :3].T + B[:3, 3]:   # points of the block the camera sees past the hands
                seen += mj.mj_ray(m, D, at, y - at, None, 1, -1, hit) > .985 and m.geom_bodyid[hit[0]] == L.cb
            cam.append([np.linalg.norm(v), *np.degrees(np.arctan2(v[:2], -v[2])), seen / len(skin)])
    Q, E = np.array(Q), np.array(E); lo, hi = (np.tile(a, 14 // len(a)) for a in (L.lo, L.hi)); room = np.degrees(np.minimum(Q - lo, hi - Q)); g = np.degrees(Q)
    pair = np.stack([110.5 - 1.025 * np.abs(g[:, 7 * s + 5]) - np.abs(g[:, 7 * s + 6]) for s in range(2)], -1); fast = np.abs(np.diff(g, axis=0)) / .02 / (1.8 * S["vel"] * .9)
    no = np.flatnonzero(~np.array(ok[pre:])); cam = np.array(cam)
    return dict(x=x, run=Path(d).name, approach=int((~np.array(ok[:pre])).sum()), refused=len(no), first_s=round(float(no[0] * TICK), 1) if len(no) else None, room=round(float(room.min()), 1), joint=int(room.min(0).argmin()) + 1,
                pair=pair.min(0).round(1).tolist(), mm=np.percentile(E[:, ::2], (50, 95), 0).round(1).T.tolist(), deg=np.percentile(E[:, 1::2], (50, 95), 0).round(1).T.tolist(),
                at_limit=[round(float((fast[:, s] > .95).any(1).mean()), 3) for s in (slice(0, 7), slice(7, 14))], bad=L.bad, elbow_deg=g[0, [3, 10]].round(0).tolist(),
                desk_cm=round(100 * float(min(low)), 1), camera=dict(m=np.percentile(cam[:, 0], (0, 100)).round(2).tolist(), off=[round(float(np.abs(cam[:, i]).max()), 1) for i in (1, 2)], seen=np.percentile(cam[:, 3], (5, 50)).round(2).tolist()), took=round(time.time() - began, 1))


if __name__ == "__main__":
    S["z"], S["vel"] = dict(np.load(sys.argv[1], allow_pickle=False)), int(sys.argv[5]) if len(sys.argv) > 5 else 30
    with mp.get_context("fork").Pool(int(sys.argv[3])) as pool:
        for r in pool.imap_unordered(one, [(x, d) for x in json.loads(sys.argv[4]) for d in sys.argv[2].split(",")]): print(json.dumps(r), flush=True)
