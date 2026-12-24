"""One fixed exam for every take6 policy (Native MuJoCo on CPU, arm model on, camera errors on in every episode).

  full     from frame 0, block displaced by up to 6 mm and 6 deg, one push of 0.3 to 0.6 N for 0.3 s in each of the three parts
           (left hand alone, both hands, right hand alone)
  start    from inside the clip (left alone, before the hand-over, both, right alone twice), one push within the next 2 s; 400 controls long
Friction 0.30 to 0.50, mass +-10 %.  The block's path is the same in every version of the reference, and so are the cases.
"ok" is chris's rule for the robot: the block was not lost and ends within 30 deg of the reference.  "lost" is where the
error first passed 20 mm or 25 deg for good (0.3 s).
--states DIR also writes the motion of the cases named by --only, for ../cube1_newclip/render_trace.py.
usage (host.sh, env.sh sourced as in training): exam.py --actor A.actor.pt --output OUT.json [--workers 4 --full 24 --start 25]
"""
import argparse
from copy import deepcopy
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation as R
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import START_HOLD
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import load_v1g_actor
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import REWARD_CONFIG, action_scales_for_saved_contract
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_evaluate import _make_env

S = {}
PARTS = ((20, 410), (430, 780), (800, 1230))          # left hand alone, both hands, right hand alone (controls)
STARTS = ((100, 240), (300, 400), (480, 740), (800, 860), (870, 1000))


def unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def cases(full, start, seed):
    out = []
    for k in range(full + start):
        rng = np.random.default_rng([seed, k])
        case = dict(kind="full" if k < full else "start", k=k, friction=float(rng.uniform(.30, .50)), mass=float(rng.uniform(.9, 1.1)))
        push = lambda first, last: dict(at=int(rng.integers(first, last)), force=(unit(rng) * rng.uniform(.3, .6)).tolist())
        if case["kind"] == "full":
            case.update(frame=0, limit=10 ** 6, pushes=[push(*p) for p in PARTS],
                        offset=[*(unit(rng) * np.radians(6) * rng.uniform()), *(unit(rng) * .006 * rng.uniform())])
        else:
            frame = int(rng.integers(*STARTS[k % len(STARTS)]))
            case.update(frame=frame, limit=400, pushes=[push(frame + 10, frame + 100)])
        out.append(case)
    return out


def run(case):
    torch.set_num_threads(1)
    _, model, ref, starts = S["scene"]
    start = int(starts[np.argmin(np.abs(starts - case["frame"]))]) if case["frame"] else 0
    controls = ref.control_intervals - start
    env = _make_env(deepcopy(model), ref, np.asarray(sorted(set(starts.tolist()) | {0}), dtype=np.int64), "cpu", controls,
                    reward_config=REWARD_CONFIG, action_config=S["action"])
    env.perception.scale = 1.
    env.domain = DomainRandomization(fixed=(case["friction"] / .7, case["mass"], 1., 1.))
    env.rng.manual_seed(1000 + case["k"])
    if "offset" in case:
        p, turn = ref.object_pose_ref[0], R.from_rotvec(case["offset"][:3])
        pose = np.r_[p[:3] + case["offset"][3:], (turn * R.from_quat(p[3:])).as_quat()]
        t32 = lambda x: torch.as_tensor(np.asarray(x, np.float32))[None]
        env.reset_bank = dict(frame=torch.tensor([0]), q=t32(ref.q_ref[0]), qd=t32(np.zeros(40)), wrist=t32(ref.wrist_pose_ref[0]),
                              wrist_twist=t32(np.zeros((2, 6))), obj=t32(pose), obj_twist=t32(np.zeros(6)), qualified=True)
        env.reset_bank_probability = 1.
    obs = env.reset(frames=start)
    data, body = env.batch.physics.data[0], env.batch.layout.object_body_id
    cursor, error, failure, states = start, [], None, []
    with torch.inference_mode():
        for _ in range(min(controls + START_HOLD, case["limit"])):
            data.xfrc_applied[body] = 0.
            for push in case["pushes"]:
                if push["at"] <= cursor < push["at"] + 15:
                    data.xfrc_applied[body, :3] = push["force"]
            try:
                out = env.step(S["actor"].simulation_action(obs), auto_reset=False)
            except Exception as exc:  # a command outside the joint or wrist range
                failure = type(exc).__name__
                break
            cursor = int(out.transition.progress.cursor[0])
            p, goal = out.state.object_pose[0].numpy(), ref.object_pose_ref[cursor]
            error.append((cursor, 1e3 * np.linalg.norm(p[:3] - goal[:3]),
                          np.degrees((R.from_quat(p[3:]) * R.from_quat(goal[3:]).inv()).magnitude())))
            if S["states"] is not None:
                states.append((cursor, out.state.finger_q[0].numpy().copy(), out.state.wrist_pose[0].numpy().copy(), p.copy()))
            if bool(out.transition.failure[0]):
                failure = "dropped" if bool(out.dropped[0]) else "tracking"
                break
            obs = out.observation
    if states:
        S["states"].mkdir(parents=True, exist_ok=True)
        frame, q, wrist, pose = (np.array(x) for x in zip(*states))
        np.savez_compressed(S["states"] / f"{case['k']:03d}.npz", frame_index=frame, actual_finger_q=q, actual_wrist_pose=wrist, actual_object_pose=pose)
    e = np.asarray(error) if error else np.full((1, 3), np.nan)
    bad = (e[:, 1] > 20) | (e[:, 2] > 25)
    sustained = np.flatnonzero(np.convolve(bad, np.ones(15), "valid") >= 15) if len(bad) >= 15 else []
    lost = int(e[sustained[0], 0]) if len(sustained) else (int(e[-1, 0]) if failure else None)
    return dict(case, start=start, failure=failure, last=int(e[-1, 0]), lost=lost, ok=bool(failure is None and e[-1, 2] <= 30),
                mm=float(np.sqrt(np.mean(e[:, 1] ** 2))), deg=float(np.sqrt(np.mean(e[:, 2] ** 2))), end_deg=float(e[-1, 2]),
                trace=[[int(a), round(float(b), 1), round(float(c), 1)] for a, b, c in e[::10]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--actor", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--full", type=int, default=24)
    p.add_argument("--start", type=int, default=25)
    p.add_argument("--seed", type=int, default=20261224)
    p.add_argument("--states", type=Path)
    p.add_argument("--only", type=int, nargs="+")
    a = p.parse_args()
    began = time.time()
    scene = open_cube1_scene(Path(os.environ["LIBRARY"]), os.environ["CLIP"], None, Path(os.environ["Q"]))
    actor, meta = load_v1g_actor(a.actor)
    S.update(states=a.states, scene=scene, actor=actor.cpu().eval(), action=action_scales_for_saved_contract(meta["physical_identity"]["action"]))
    todo = [c for c in cases(a.full, a.start, a.seed) if a.only is None or c["k"] in a.only]
    with mp.get_context("fork").Pool(a.workers) as pool:
        rows = sorted(pool.imap_unordered(run, todo), key=lambda r: r["k"])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(actor=str(a.actor), reference=scene[2].sha256, rows=rows)) + "\n")
    full, start = ([r for r in rows if r["kind"] == k] for k in ("full", "start"))
    lost = [r["lost"] for r in full if not r["ok"] and r["lost"] is not None]
    where = [sum(lo <= x < hi for x in lost) for lo, hi in ((0, 427), (427, 795), (795, 10 ** 6))]
    good = [r for r in full if r["ok"]]
    print(f"EXAM {a.actor.name} full {len(good)}/{len(full)} start {sum(r['ok'] for r in start)}/{len(start)} | full runs lost in left alone/both/right alone "
          f"{where} | tracked {np.mean([r['mm'] for r in good]) if good else float('nan'):.1f} mm {np.mean([r['deg'] for r in good]) if good else float('nan'):.1f} deg"
          f" | {round(time.time() - began)} s", flush=True)


if __name__ == "__main__":
    main()
