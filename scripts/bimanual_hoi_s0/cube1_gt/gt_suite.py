"""Cube1 robustness suite for full-trajectory reliability (Native MuJoCo, CPU pool, arm model on).

Every case starts at frame 0 unless it is a multi-start case, and runs to the end of the reference. Families:
  nominal; initial object offsets (position / rotation); start holds (frame 0 repeated N controls);
  friction x mass corners; short object velocity kicks ("slips") at chosen steps; multi-start.

Per case: completion, held controls, first deviation step (first control where position or rotation leaves the
band) and the count of controls with both position and rotation inside the band, for a loose band (20 mm / 25 deg)
and a tight band (10 mm / 15 deg). Observation mode follows DEXGYM_GT_OBS (ground truth) or the camera layout.

usage: gt_suite.py --actor A.actor.pt [--migrate] --output DIR [--workers 30] [--families ...]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.mdp import GT_OBS, START_HOLD
from dexgym.tasks.direct.bimanual_hoi_s0.ppo_evaluate import geometry_depth, initialize_case
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import (
    V1GActor, _OBJECT_TWIST, _OBJECT_TWIST_ERROR, load_v1g_actor)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import REWARD_CONFIG, action_scales_for_saved_contract
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_evaluate import _make_env

BANDS = {"loose": (20., 25.), "tight": (10., 15.)}
CORNERS = ((.7, .95, 1., 1.), (1.3, .95, 1., 1.), (.7, 1.05, 1., 1.), (1.3, 1.05, 1., 1.))
KICK_STEPS = (300, 519, 710)
_STATE = {}


def migrate_actor(state):
    """Actor-only form of enable_true_object_twist (same function on ground-truth inputs)."""
    state = dict(state)
    mean, var, weight = state["norm.mean"].clone(), state["norm.var"].clone(), state["net.0.weight"].clone()
    assert not bool(var[_OBJECT_TWIST].any())
    weight[:, _OBJECT_TWIST] = weight[:, _OBJECT_TWIST_ERROR]
    mean[_OBJECT_TWIST], var[_OBJECT_TWIST] = mean[_OBJECT_TWIST_ERROR], var[_OBJECT_TWIST_ERROR]
    mean[_OBJECT_TWIST_ERROR] = 0.
    state.update({"net.0.weight": weight, "norm.mean": mean, "norm.var": var})
    return state


def held_reference(reference, hold):
    """Frame 0 repeated `hold` extra controls at rest, then the original reference."""
    n = reference.num_states
    fields = {}
    for name, value in vars(reference).items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and len(value) == n and name not in ("timestamps", "frame_ids"):
            head = np.repeat(value[:1], hold, axis=0)
            if name in ("qd_ref", "wrist_twist_ref", "object_twist_ref"):
                head = np.zeros_like(head)
            if name == "command_rate":
                head = np.zeros_like(head)
            fields[name] = np.concatenate((head, value), axis=0)
    fields["timestamps"] = np.arange(n + hold, dtype=reference.timestamps.dtype) * float(reference.timestamps[1] - reference.timestamps[0])
    fields["frame_ids"] = np.arange(n + hold, dtype=reference.frame_ids.dtype)
    return replace(reference, **fields)


def _init(shared):
    torch.set_num_threads(1)
    scene = open_cube1_scene(Path(shared["library"]), shared["clip"], None, Path(shared["qualification"]))
    actor, metadata = load_v1g_actor(Path(shared["actor"]))
    if shared["migrate"]:
        actor = V1GActor.from_state_dict(migrate_actor(actor.state_dict()))
    _STATE.update(scene=scene, actor=actor.cpu().eval(), trace_dir=shared.get("trace_dir"),
                  action=action_scales_for_saved_contract(metadata["physical_identity"]["action"]))


def _rot_deg(a, b):
    return np.degrees((Rotation.from_quat(a) * Rotation.from_quat(b).inv()).magnitude())


def run_case(case):
    # A multi-start frame whose reference fingers sit just outside the joint range: use the next qualified frame.
    starts = _STATE["scene"][3]
    for _ in range(20):
        try:
            return _run_case(case)
        except ValueError as error:
            if "joint range" not in str(error) or not case.get("start"):
                raise
            later = starts[starts > case["start"]]
            if not len(later):
                raise
            case = dict(case, start=int(later.min()), start_shifted=True)
    raise RuntimeError("No usable start")


def _run_case(case):
    asset, model, reference, starts = _STATE["scene"]
    actor = _STATE["actor"]
    hold = case.get("hold", 0)
    ref = held_reference(reference, hold) if hold else reference
    start = case.get("start", 0)
    controls = ref.control_intervals - start
    model = deepcopy(model)
    env = _make_env(model, ref, np.asarray(sorted(set(starts.tolist()) | {0}), dtype=np.int64) if not hold
                    else np.asarray([0], dtype=np.int64), "cpu", controls,
                    reward_config=REWARD_CONFIG, action_config=_STATE["action"])
    if env.perception is None:
        raise RuntimeError("Set DEXGYM_EVAL_ARM=1: the suite runs with the real-arm model")
    # EVAL_PERCEPTION_SCALE: sensing noise, bias and object latency of the training perception model (0 = exact).
    env.perception.scale = float(os.environ.get("EVAL_PERCEPTION_SCALE", 0.))
    # GT_SUITE_FRICTION: nominal hand-cube friction of every case (model 0.7; real palm 0.22); corners scale it.
    base = float(os.environ.get("GT_SUITE_FRICTION", .7)) / .7
    if case.get("domain") is not None or base != 1.:
        from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization

        domain = list(case.get("domain") or (1., 1., 1., 1.))
        domain[0] *= base
        env.domain = DomainRandomization(fixed=domain)
    env.rng.manual_seed(20261217)
    if case.get("rest"):  # start at rest: zero finger, wrist and object velocity (as a real handover)
        env.static_starts = 1.
    pose = None if case.get("pose") is None else np.asarray(case["pose"])
    obs = initialize_case(env, start, pose)
    kicks = {int(k["step"]): k for k in case.get("kicks", ())}
    layout = env.batch.layout
    frames, poses, states = [], [], []
    failure = None
    with torch.inference_mode():
        # A start hold (DEXGYM_START_HOLD) spends its controls before the cursor moves: run that much longer
        # (past the horizon's timeout flag, which this loop does not act on).
        for offset in range(1, controls + START_HOLD + 1):
            action = actor.simulation_action(obs)
            try:
                step = env.step(action, auto_reset=False)
            except Exception as error:  # infeasible command
                failure = dict(kind=type(error).__name__, step=offset)
                break
            frames.append(int(step.transition.progress.cursor[0]))
            poses.append(step.state.object_pose[0].numpy().copy())
            if _STATE.get("trace_dir"):
                states.append((step.state.finger_q[0].numpy().copy(), step.state.wrist_pose[0].numpy().copy()))
            if bool(step.transition.failure[0]):
                failure = dict(kind="dropped" if bool(step.dropped[0]) else "tracking", step=offset)
                break
            obs = step.observation
            kick = kicks.get(start + offset)
            if kick is not None:
                data = env.batch.physics.data[0]
                qvel = np.asarray(layout.object_qvel)
                data.qvel[qvel[:3]] += np.asarray(kick["linear_m_s"])
                data.qvel[qvel[3:]] += np.asarray(kick["angular_rad_s"])
                env._state = env.batch.state()
                obs = env._observation()
    frames, poses = np.asarray(frames, dtype=np.int64), np.asarray(poses)
    goal = ref.object_pose_ref[frames] if len(frames) else np.zeros((0, 7))
    position = 1000 * np.linalg.norm(poses[:, :3] - goal[:, :3], axis=1) if len(frames) else np.zeros(0)
    rotation = _rot_deg(poses[:, 3:], goal[:, 3:]) if len(frames) else np.zeros(0)
    # Steps counted on the original trajectory (a hold's extra controls are not counted as progress).
    progress = frames - hold
    total = reference.control_intervals - max(start - hold, 0) if not hold else reference.control_intervals
    row = dict({k: v for k, v in case.items() if k != "pose"}, controls=int(controls), held=int(len(frames)),
               complete=bool(failure is None and len(frames) == controls + START_HOLD), failure=failure,
               end_frame=int(progress[-1]) if len(progress) else start,
               position_mm_rms=float(np.sqrt(np.mean(position ** 2))) if len(position) else None,
               rotation_deg_rms=float(np.sqrt(np.mean(rotation ** 2))) if len(rotation) else None,
               rotation_deg_p95=float(np.percentile(rotation, 95)) if len(rotation) else None)
    for name, (p_mm, r_deg) in BANDS.items():
        ok = (position <= p_mm) & (rotation <= r_deg)
        bad = np.flatnonzero(~ok)
        counted = progress >= 0
        row[f"ok_{name}"] = int((ok & counted).sum())
        row[f"ok_{name}_fraction"] = float((ok & counted).sum() / max(1, total))
        row[f"first_deviation_{name}"] = int(progress[bad[0]]) if len(bad) else None
    if _STATE.get("trace_dir") and states:
        np.savez_compressed(Path(_STATE["trace_dir"]) / f'{case["index"]:03d}.npz',
                            frame_index=np.maximum(progress, 0), actual_finger_q=np.stack([a for a, _ in states]),
                            actual_wrist_pose=np.stack([b for _, b in states]), actual_object_pose=poses,
                            physical_time_s=np.arange(1, len(poses) + 1) * .02)
    row["trace"] = dict(frame=progress.tolist(), position_mm=position.round(2).tolist(),
                        rotation_deg=rotation.round(2).tolist())
    return row


def offset_cases(scene, seed=20261217, hard=False):
    asset, model, reference, starts = scene
    from types import SimpleNamespace
    from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout

    probe = SimpleNamespace(model=model, reference=reference,
                            batch=SimpleNamespace(layout=Layout(model, object_asset=asset)))
    nominal = reference.object_pose_ref[0]
    proposals = []
    if hard:
        rng = np.random.default_rng(seed + 100)
        for _ in range(40):
            d, a = rng.normal(size=(2, 3))
            proposals.append(dict(group="offset_hard", offset_mm=(d / np.linalg.norm(d) * rng.uniform(4, 8)).tolist(),
                                  rotvec_deg=(a / np.linalg.norm(a) * rng.uniform(4, 8)).tolist()))
    for axis in (range(3) if not hard else ()):
        for sign in (-1, 1):
            for mm in (1., 2., 3.):
                proposals.append(dict(group="offset_pos", offset_mm=[sign * mm * (axis == k) for k in range(3)],
                                      rotvec_deg=[0., 0., 0.]))
    for axis in (range(3) if not hard else ()):
        for sign in (-1, 1):
            for deg in (2., 4.):
                proposals.append(dict(group="offset_rot", offset_mm=[0., 0., 0.],
                                      rotvec_deg=[sign * deg * (axis == k) for k in range(3)]))
    rng = np.random.default_rng(seed)
    for _ in range(10 if not hard else 0):
        d, a = rng.normal(size=(2, 3))
        proposals.append(dict(group="offset_mixed", offset_mm=(d / np.linalg.norm(d) * rng.uniform(2, 4)).tolist(),
                              rotvec_deg=(a / np.linalg.norm(a) * rng.uniform(2, 4)).tolist()))
    cases = []
    for case in proposals:
        pose = nominal.copy()
        pose[:3] += np.asarray(case["offset_mm"]) / 1000
        pose[3:] = (Rotation.from_rotvec(np.radians(case["rotvec_deg"])) * Rotation.from_quat(nominal[3:])).as_quat()
        depth = geometry_depth(probe, 0, pose)
        if np.isfinite(depth) and depth <= .002:
            cases.append(dict(case, pose=pose.tolist()))
    return cases


def kick_cases(seed=20261218, hard=False):
    rng = np.random.default_rng(seed + 100 * hard)
    cases = []
    sizes = ((("linear", .05), ("linear", .10), ("angular", 1.), ("angular", 2.)) if not hard else
             (("linear", .2), ("angular", 4.)))
    for step in (KICK_STEPS if not hard else (150, 300, 450, 519, 600, 710, 730, 800)):
        for kind, size in sizes:
            for _ in range(2):
                v = rng.normal(size=3)
                v = v / np.linalg.norm(v) * size
                kick = dict(step=step, linear_m_s=v.tolist() if kind == "linear" else [0., 0., 0.],
                            angular_rad_s=v.tolist() if kind == "angular" else [0., 0., 0.])
                cases.append(dict(group=f"kick_{kind}" + "_hard" * hard, kick_step=step, kick_size=size, kicks=[kick]))
    return cases


def stress_cases(scene, seed=20261219, count=40):
    """Combined perturbations: a qualified start offset, a friction x mass corner, a start hold and 2-4 kicks."""
    rng = np.random.default_rng(seed)
    poses = [c for c in offset_cases(scene) + offset_cases(scene, hard=True) if np.linalg.norm(c["offset_mm"]) >= 2
             or np.linalg.norm(c["rotvec_deg"]) >= 2]
    cases = []
    for k in range(count):
        offset = poses[rng.integers(len(poses))]
        kicks = []
        for step in sorted(rng.choice(np.arange(40, 900), size=rng.integers(2, 5), replace=False)):
            v, w = rng.normal(size=(2, 3))
            kicks.append(dict(step=int(step), linear_m_s=(v / np.linalg.norm(v) * rng.uniform(.05, .15)).tolist(),
                              angular_rad_s=(w / np.linalg.norm(w) * rng.uniform(1., 3.)).tolist()))
        cases.append(dict(group="stress", pose=offset["pose"], offset_mm=offset["offset_mm"],
                          rotvec_deg=offset["rotvec_deg"], hold=int(rng.choice([0, 0, 10, 30])),
                          domain=(float(rng.choice([.6, .8, 1.2, 1.4])), float(rng.choice([.95, 1.05])), 1., 1.),
                          kicks=kicks))
    return cases


def build_cases(scene, families):
    reference, starts = scene[2], scene[3]
    cases = []
    if "nominal" in families:
        cases.append(dict(group="nominal"))
    if "offset" in families:
        cases += offset_cases(scene)
    if "hold" in families:
        cases += [dict(group="hold", hold=h) for h in (5, 15, 30, 60)]
    if "corner" in families:
        cases += [dict(group="corner", domain=c) for c in CORNERS]
    if "kick" in families:
        cases += kick_cases()
    if "offset_hard" in families:
        cases += [c for c in offset_cases(scene, hard=True)][:24]
    if "kick_hard" in families:
        cases += kick_cases(hard=True)
    if "corner_wide" in families:
        cases += [dict(group="corner_wide", domain=(f, m, k, d)) for f in (.6, .8, 1.2, 1.4) for m in (.95, 1.05)
                  for k, d in ((1., 1.),)]
        cases += [dict(group="corner_actuator", domain=(1., 1., k, d)) for k in (.85, 1.15) for d in (.8, 1.2)]
    if "stress" in families:
        cases += stress_cases(scene)
    if "multi" in families:
        for target in range(25, reference.control_intervals - 60, 25):
            start = int(starts[np.argmin(np.abs(starts - target))])
            cases.append(dict(group="multi_start", start=start))
    if "multi_rest" in families:
        for target in range(25, reference.control_intervals - 60, 25):
            start = int(starts[np.argmin(np.abs(starts - target))])
            cases.append(dict(group="multi_rest", start=start, rest=True))
    return cases


def summarize(rows):
    groups = {}
    for group in dict.fromkeys(r["group"] for r in rows):
        g = [r for r in rows if r["group"] == group]
        groups[group] = dict(
            cases=len(g), complete=sum(r["complete"] for r in g),
            ok_loose_fraction_mean=round(float(np.mean([r["ok_loose_fraction"] for r in g])), 4),
            ok_tight_fraction_mean=round(float(np.mean([r["ok_tight_fraction"] for r in g])), 4),
            first_deviation_loose_median=float(np.median([r["first_deviation_loose"] if r["first_deviation_loose"]
                                                          is not None else 10_000 for r in g])),
            end_frame_median=float(np.median([r["end_frame"] for r in g])))
    frame0 = [r for r in rows if r["group"] not in ("multi_start", "multi_rest")]
    total = dict(cases=len(rows), complete=sum(r["complete"] for r in rows),
                 frame0_cases=len(frame0), frame0_complete=sum(r["complete"] for r in frame0),
                 ok_loose_fraction_mean=round(float(np.mean([r["ok_loose_fraction"] for r in rows])), 4),
                 ok_tight_fraction_mean=round(float(np.mean([r["ok_tight_fraction"] for r in rows])), 4))
    return dict(total=total, groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--migrate", action="store_true", help="Camera-trained actor evaluated on ground truth")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=30)
    parser.add_argument("--families", nargs="+", default=["nominal", "offset", "hold", "corner", "kick", "multi",
                                                                "offset_hard", "kick_hard", "corner_wide", "stress"])
    parser.add_argument("--traces", action="store_true", help="Save per-case state traces for rendering")
    args = parser.parse_args()
    if args.migrate and not GT_OBS:
        raise ValueError("--migrate evaluates on ground-truth observations: set DEXGYM_GT_OBS=1")
    shared = dict(library=os.environ["LIBRARY"], clip=os.environ["CLIP"], qualification=os.environ["Q"],
                  actor=str(args.actor), migrate=args.migrate,
                  trace_dir=str(args.output / "traces") if args.traces else None)
    if args.traces:
        (args.output / "traces").mkdir(parents=True, exist_ok=True)
    _init(shared)
    cases = build_cases(_STATE["scene"], args.families)
    for index, case in enumerate(cases):
        case["index"] = index
    args.output.mkdir(parents=True, exist_ok=True)
    began = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(shared,)) as pool:
        rows = list(pool.map(run_case, cases))
    summary = summarize(rows)
    summary.update(actor=str(args.actor), migrate=args.migrate, ground_truth_observation=GT_OBS,
                   nominal_friction=float(os.environ.get("GT_SUITE_FRICTION", .7)),
                   perception_scale=float(os.environ.get("EVAL_PERCEPTION_SCALE", 0.)),
                   start_hold=int(os.environ.get("DEXGYM_START_HOLD", 0)),
                   wall_seconds=round(time.time() - began, 1))
    (args.output / "cases.json").write_text(json.dumps(rows))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
