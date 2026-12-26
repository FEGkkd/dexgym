"""Start states of a hand-placed cube: the hands wait closed in the start pose, a cube is lowered in with a large
placement error and let go; the resting (or still slipping) state becomes a training or test start (frame 0).

Varied per sample: placement error up to MM / DEG, approach direction, friction, cube mass and how far the real
fingers stay behind their command.  The bank file has the DEXGYM_RESET_BANK layout.
usage (via host.sh, CPU): placement_bank.py OUT.npz COUNT SEED MM DEG WORKERS
"""
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference

G = {}


def sample(seed):
    import dataclasses
    import mujoco
    from dexgym.tasks.direct.bimanual_hoi_s0.physics.native import NativePhysics
    ref, asset, mm, deg = G["ref"], G["asset"], G["mm"], G["deg"]
    rng = np.random.default_rng(seed)
    model = asset.load_model()
    model.geom_friction *= rng.uniform(.20, .286) / .7
    physics = NativePhysics(model)
    layout, body = physics.layout, physics.layout.object_body_id
    mass = rng.uniform(.8, 1.2)
    model.body_mass[body] *= mass
    model.body_inertia[body] *= mass
    unit = lambda: (lambda v: v / np.linalg.norm(v))(rng.normal(size=3))
    start = ref.initial_state(0)
    shift, turn = unit() * rng.uniform(0, mm) * 1e-3, unit() * np.radians(rng.uniform(0, deg))
    goal = ref.object_pose_ref[0]
    pose = np.r_[goal[:3] + shift, (R.from_rotvec(turn) * R.from_quat(goal[3:])).as_quat()]
    way = np.array([float(x) for x in os.environ.get("EASY_APPROACH", "0,0,1").split(",")])  # from above unless set
    tilt = R.from_rotvec(np.r_[rng.normal(size=2) * np.radians(12), 0]).apply(way / np.linalg.norm(way))
    # Fingers rest short of their command by up to 0.07 rad (friction and gravity in the real hand).
    lag = rng.uniform(0, .07) * rng.uniform(0, 1, 40) * np.where(rng.random(40) < .5, -1, 1)
    fingers = np.clip(ref.q_ref[0] + lag, layout.lower + 1e-5, layout.upper - 1e-5)
    data = physics.data[0]
    q3, v = np.asarray(layout.object_qpos), np.asarray(layout.object_qvel)

    def touching():
        return any(c.dist < 2e-4 and (model.geom_bodyid[c.geom[0]] == body) != (model.geom_bodyid[c.geom[1]] == body)
                   for c in data.contact[:data.ncon])
    # Raise the cube along the approach until it is clear of both hands, then lower it at 0.1 m/s until it touches.
    height = 0.
    for height in np.arange(0, .12, .001):
        physics.reset(initial_state=dataclasses.replace(
            start, object_pose=np.r_[pose[:3] + tilt * height, pose[3:]], object_twist=np.zeros(6),
            finger_q=fingers, finger_qd=np.zeros(40), wrist_twist=np.zeros((2, 6))))
        if not touching():
            break
    else:
        return None
    physics.set_finger_targets(fingers)
    physics.set_wrist_targets(ref.wrist_pose_ref[0])
    down = height + .004
    released = False
    for _ in range(int(down / .002) + 1):
        data.qvel[v[:3]], data.qvel[v[3:]] = -tilt * .1, 0.
        state = physics.step_control()
        if touching():
            released = True
            break
    settle = int(rng.integers(5, 75))  # 0.1 to 1.5 s after the release: some cubes still slip
    for _ in range(settle):
        state = physics.step_control()
    p, r = state.object_pose[0].copy(), None
    dp = 1e3 * np.linalg.norm(p[:3] - goal[:3])
    dr = np.degrees((R.from_quat(p[3:]) * R.from_quat(goal[3:]).inv()).magnitude())
    if dp > 45 or dr > 60 or np.linalg.norm(state.object_twist[0, :3]) > .5:
        return dict(ok=False, dp=dp, dr=dr)
    return dict(ok=True, dp=dp, dr=dr, asked=[1e3 * np.linalg.norm(shift), np.degrees(np.linalg.norm(turn))],
                q=state.finger_q[0].copy(), qd=state.finger_qd[0].copy(), wrist=state.wrist_pose[0].copy(),
                wrist_twist=state.wrist_twist[0].copy(), obj=p, obj_twist=state.object_twist[0].copy())


def main():
    out, count, seed, mm, deg, workers = sys.argv[1], *(int(x) for x in sys.argv[2:4]), *(float(x) for x in sys.argv[4:6]), int(sys.argv[6])
    asset, _, ref, _ = open_reference(Path(os.environ["LIBRARY"]), os.environ["CLIP"])
    G.update(ref=ref, asset=asset, mm=mm, deg=deg)
    began = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        rows = pool.map(sample, range(seed, seed + count), chunksize=8)
    good = [r for r in rows if r and r["ok"]]
    fields = {k: np.stack([r[k] for r in good]).astype(np.float32) for k in ("q", "qd", "wrist", "wrist_twist", "obj", "obj_twist")}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, frame=np.zeros(len(good), np.int64), **fields, dp=[r["dp"] for r in good], dr=[r["dr"] for r in good])
    dp, dr = (np.array([r[k] for r in good]) for k in ("dp", "dr"))
    print(json.dumps(dict(samples=count, kept=len(good), blocked=sum(r is None for r in rows), lost=sum(bool(r) and not r["ok"] for r in rows),
                          rest_mm=np.percentile(dp, (50, 90, 99)).round(1).tolist(), rest_deg=np.percentile(dr, (50, 90, 99)).round(1).tolist(),
                          seconds=round(time.time() - began))), flush=True)


main()
