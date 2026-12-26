"""Robustness test of one teacher on the easy-start clip (Native MuJoCo on CPU, real-arm model on, exact cube pose).

Families (every case runs to the end of the clip; hand-cube friction 0.20-0.40 unless given):
  nominal   frame-0 start at friction 0.20 / 0.22 / 0.26 / 0.30 / 0.40
  place     start from a hand-placed cube with a large placement error (placement_bank.py, test seeds)
  force     pushes: a constant force (0.3 / 0.6 / 1.0 N; the cube weighs about 0.67 N) for 0.3 s at three random times
  torque    twists: a constant torque (5 / 10 / 20 mN m) for 0.3 s at three random times
  hit       sudden velocity changes: 0.1 / 0.2 / 0.3 m/s together with 2 / 4 / 6 rad/s at three random times
  offset    start in mid-clip with hands and cube displaced together by 8 / 12 / 15 deg and 8 / 12 / 15 mm
            (the policy can move a wrist at most 25 mm / 15 deg away from the reference)
  inhand    start in mid-clip, at rest, with the cube turned and shifted between the hands: 10 deg 5 mm / 20 deg 8 mm / 30 deg 10 mm
  mixed     a placed start and one push, one twist and one hit of the middle size
Set DEXGYM_COMMAND_DELAY_PROB, DEXGYM_ARM_CALIBRATION or DEXGYM_GT_OBJECT_DELAY for tests with execution errors.
usage (via host.sh): robust_suite.py --actor A.actor.pt --bank BANK.npz --output OUT.json [--workers N] [--per N] [--families ...]
"""
import argparse
from copy import deepcopy
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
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
SIZES = dict(force=(.3, .6, 1.), torque=(.005, .010, .020), hit=((.1, 2.), (.2, 4.), (.3, 6.)),
             offset=((8., 8.), (12., 12.), (15., 15.)), inhand=((10., 5.), (20., 8.), (30., 10.)))


# SUITE_SCALE multiplies the pushes, twists and hits (also those of "mixed"): 2 = twice as strong as the training range.
SCALE = float(os.environ.get("SUITE_SCALE", 1.))


def unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def cases(families, per, controls, bank_size, seed=int(os.environ.get("SUITE_SEED", 20261223))):  # other seeds: model selection
    out = []

    def add(family, size, k):
        rng = np.random.default_rng([seed, list(SIZES).index(family) if family in SIZES else 9, k,
                                     0 if size is None else size])
        case = dict(family=family, size=size, k=k, friction=float(rng.uniform(.20, .40)), start=0, events=[])
        times = sorted(int(t) for t in rng.integers(20, controls - 40, 3))
        if family in ("place", "mixed") and bank_size:
            case["bank"] = int(rng.integers(bank_size))
        if family == "force":
            case["events"] = [dict(at=t, length=15, wrench=[*(unit(rng) * SIZES["force"][size]), 0, 0, 0]) for t in times]
        if family == "torque":
            case["events"] = [dict(at=t, length=15, wrench=[0, 0, 0, *(unit(rng) * SIZES["torque"][size])]) for t in times]
        if family == "hit":
            v, w = SIZES["hit"][size]
            case["events"] = [dict(at=t, twist=[*(unit(rng) * v), *(unit(rng) * w)]) for t in times]
        if family == "offset":
            deg, mm = SIZES["offset"][size]
            case.update(start=int(rng.integers(90, controls - 100)), rigid=[*(unit(rng) * np.radians(deg)), *(unit(rng) * mm / 1000)])
        if family == "inhand":
            deg, mm = SIZES["inhand"][size]
            case["start"] = int(rng.integers(90, controls - 100))
            case["cube"] = [[*(unit(rng) * np.radians(deg)), *(unit(rng) * mm / 1000)] for _ in range(60)]
        if family == "mixed":
            case["events"] = [dict(at=times[0], length=15, wrench=[*(unit(rng) * .6), 0, 0, 0]),
                              dict(at=times[1], length=15, wrench=[0, 0, 0, *(unit(rng) * .010)]),
                              dict(at=times[2], twist=[*(unit(rng) * .2), *(unit(rng) * 4.)])]
        out.append(case)
    if "nominal" in families:
        out += [dict(family="nominal", size=None, k=i, friction=f, start=0, events=[]) for i, f in enumerate((.20, .22, .26, .30, .40))]
    for family in families:
        if family == "nominal":
            continue
        for size in range(3) if family in SIZES else (None,):
            for k in range(per if family in SIZES else 3 * per):
                add(family, size, k)
    return out


def run(case):
    torch.set_num_threads(1)
    if os.environ.get("SUITE_FRICTION"):  # the same cases at one friction: is a failure a question of grip?
        case = dict(case, friction=float(os.environ["SUITE_FRICTION"]))
    case = dict(case, events=[{k: [SCALE * x for x in v] if k in ("wrench", "twist") else v for k, v in e.items()}
                              for e in case["events"]])
    asset, model, ref, starts = S["scene"]
    start = int(starts[np.argmin(np.abs(starts - case["start"]))])
    controls = ref.control_intervals - start
    env = _make_env(deepcopy(model), ref, np.asarray(sorted(set(starts.tolist()) | {0}), dtype=np.int64), "cpu", controls,
                    reward_config=REWARD_CONFIG, action_config=S["action"])
    env.perception.scale = float(os.environ.get("EVAL_PERCEPTION_SCALE", 0.))
    env.domain = DomainRandomization(fixed=(case["friction"] / .7, 1., 1., 1.))
    env.rng.manual_seed(1000 + case["k"])
    env.reset_rigid = env.object_push = env.object_kicks = env.reset_object_noise = None
    env.reset_bank, env.reset_bank_probability = None, 0.
    t32 = lambda x: torch.as_tensor(np.asarray(x, np.float32))[None]
    if "bank" in case:
        z = S["bank"]
        env.reset_bank = dict({k: torch.as_tensor(z[k][case["bank"]:case["bank"] + 1]) for k in
                               ("frame", "q", "qd", "wrist", "wrist_twist", "obj", "obj_twist")}, qualified=True)
        env.reset_bank["frame"] = env.reset_bank["frame"].long()
        env.reset_bank_probability = 1.
    if "cube" in case:  # the first proposed offset that does not press the cube into a hand
        import mujoco
        layout, depth = env.batch.layout, []
        probe = mujoco.MjData(model)
        probe.qpos[layout.finger_qpos] = ref.q_ref[start]
        probe.qpos[layout.wrist_qpos] = ref.wrist_pose_ref[start][:, [0, 1, 2, 6, 3, 4, 5]]
        goal = ref.object_pose_ref[start]
        for proposal in case["cube"]:
            p = np.r_[goal[:3] + proposal[3:], (R.from_rotvec(proposal[:3]) * R.from_quat(goal[3:])).as_quat()]
            probe.qpos[layout.object_qpos] = p[[0, 1, 2, 6, 3, 4, 5]]
            mujoco.mj_fwdPosition(model, probe)
            body = layout.object_body_id
            depth.append((max([0.] + [-c.dist for c in probe.contact[:probe.ncon]
                                      if body in (model.geom_bodyid[c.geom[0]], model.geom_bodyid[c.geom[1]])]), p))
        overlap, p = min(depth, key=lambda d: d[0])
        case = dict({k: x for k, x in case.items() if k != "cube"}, overlap_mm=1e3 * overlap)
        env.reset_bank = dict(frame=torch.tensor([start]), q=t32(ref.q_ref[start]), qd=t32(np.zeros(40)),
                              wrist=t32(ref.wrist_pose_ref[start]), wrist_twist=t32(np.zeros((2, 6))),
                              obj=t32(p), obj_twist=t32(np.zeros(6)), qualified=True)
        env.reset_bank_probability = 1.
    if "rigid" in case:
        turn, shift = R.from_rotvec(case["rigid"][:3]), np.asarray(case["rigid"][3:])
        centre = ref.object_pose_ref[start, :3]
        move = lambda p: np.r_[turn.apply(p[:3] - centre) + centre + shift, (turn * R.from_quat(p[3:])).as_quat()]
        env.reset_bank = dict(frame=torch.tensor([start]), q=t32(ref.q_ref[start]), qd=t32(np.zeros(40)),
                              wrist=t32(np.stack([move(p) for p in ref.wrist_pose_ref[start]])), wrist_twist=t32(np.zeros((2, 6))),
                              obj=t32(move(ref.object_pose_ref[start])), obj_twist=t32(np.zeros(6)), qualified=True)
        env.reset_bank_probability = 1.
    obs = env.reset(frames=start)
    if hasattr(S["actor"], "begin"):  # a Student: new episode, zero memory
        S["actor"].begin(env)
    layout, data = env.batch.layout, env.batch.physics.data[0]
    v, body = np.asarray(layout.object_qvel), layout.object_body_id
    error, gap, failure = [], [], None
    lag = None
    with torch.inference_mode():
        for step in range(controls + START_HOLD):
            data.xfrc_applied[body] = 0.
            for e in case["events"]:
                if "wrench" in e and e["at"] <= step < e["at"] + e["length"]:
                    data.xfrc_applied[body] = e["wrench"]
                if "twist" in e and step == e["at"]:
                    data.qvel[v] += np.asarray(e["twist"])
            try:
                out = env.step(S["actor"].simulation_action(obs), auto_reset=False)
            except Exception as exc:  # infeasible command
                failure = type(exc).__name__
                break
            goal = ref.object_pose_ref[int(out.transition.progress.cursor[0])]
            p = out.state.object_pose[0].numpy()
            error.append((1e3 * np.linalg.norm(p[:3] - goal[:3]),
                          np.degrees((R.from_quat(p[3:]) * R.from_quat(goal[3:]).inv()).magnitude())))
            gap.append(float((env.sent_command.finger_q[0] - out.state.finger_q[0]).abs().max()))
            if bool(out.transition.failure[0]):
                failure = "dropped" if bool(out.dropped[0]) else "tracking"
                break
            obs = out.observation
    e = np.asarray(error) if error else np.full((1, 2), np.nan)
    row = {k: x for k, x in case.items() if k != "events"}
    # every fifth control: position error (mm), rotation error (deg), largest finger target-to-actual gap (rad)
    row["trace"] = [[round(float(a), 2), round(float(b), 1), round(float(g), 3)] for (a, b), g in zip(e[::5], gap[::5])]
    row.update(start=start, complete=failure is None, failure=failure, ran=len(error), of=controls + START_HOLD,
               pos_rms=float(np.sqrt(np.mean(e[:, 0] ** 2))), rot_rms=float(np.sqrt(np.mean(e[:, 1] ** 2))),
               rot_p95=float(np.percentile(e[:, 1], 95)), end=[float(x) for x in e[-25:].mean(0)],
               tight=float(np.mean((e[:, 0] < 10) & (e[:, 1] < 15)) * len(error) / (controls + START_HOLD)),
               gap_max=max(gap, default=np.nan), gap_p99=float(np.percentile(gap, 99)) if gap else np.nan)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--actor", type=Path, required=True)
    p.add_argument("--bank", type=Path)  # none: a clip without hand-placed starts ("place" is left out, "mixed" starts normally)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--per", type=int, default=8)
    p.add_argument("--families", nargs="+", default=["nominal", "place", "force", "torque", "hit", "offset", "inhand", "mixed"])
    a = p.parse_args()
    began = time.time()
    scene = open_cube1_scene(Path(os.environ["LIBRARY"]), os.environ["CLIP"], None, Path(os.environ["Q"]))
    if a.actor.name.endswith(".student.pt"):
        sys.path.append(str(Path(__file__).resolve().parent / "stage1"))
        from model import StudentPolicy
        actor = StudentPolicy(a.actor)
        action = actor.ck["action"]
    else:
        actor, meta = load_v1g_actor(a.actor)
        actor, action = actor.cpu().eval(), meta["physical_identity"]["action"]
    S.update(scene=scene, actor=actor, action=action_scales_for_saved_contract(action),
             bank=None if a.bank is None else dict(np.load(a.bank)))
    if a.bank is None:
        a.families = [f for f in a.families if f != "place"]
    todo = cases(a.families, a.per, scene[2].control_intervals, 0 if a.bank is None else len(S["bank"]["frame"]))
    with mp.get_context("fork").Pool(a.workers) as pool:
        rows = list(pool.imap_unordered(run, todo))
    # A start whose very first command is outside the wrist range is not a test of the policy: leave it out, but say so.
    impossible = [r for r in rows if r["ran"] == 0 and r["failure"] == "CommandInfeasible"]
    rows = [r for r in rows if r not in impossible]
    rows.sort(key=lambda r: (r["family"], -1 if r["size"] is None else r["size"], r["k"]))
    groups = {}
    for r in rows:
        groups.setdefault(r["family"] + ("" if r["size"] is None else str(r["size"] + 1)), []).append(r)
    mean = lambda g, k: round(float(np.nanmean([r[k] for r in g])), 2)
    summary = {k: dict(complete=sum(r["complete"] for r in g), cases=len(g), tight=mean(g, "tight"), pos_rms=mean(g, "pos_rms"),
                       rot_rms=mean(g, "rot_rms"), gap_max=round(float(np.nanmax([r["gap_max"] for r in g])), 2)) for k, g in groups.items()}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(actor=str(a.actor), summary=summary, rows=rows, impossible=impossible)) + "\n")
    done, total = sum(r["complete"] for r in rows), len(rows)
    print(f"complete {done}/{total} tight {mean(rows, 'tight')} | " + " ".join(
        f"{k} {v['complete']}/{v['cases']}" for k, v in summary.items()) +
        f" | nominal {summary.get('nominal', {}).get('pos_rms')} mm {summary.get('nominal', {}).get('rot_rms')} deg"
        f" gap {max(v['gap_max'] for v in summary.values())} | left out {len(impossible)} | {round(time.time() - began)} s", flush=True)


if __name__ == "__main__":
    main()
