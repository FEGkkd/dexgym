"""Cube1 robustness suite on the aligned teleop sim2sim (Marvin arms + Hand 2.2, field TeleopCore, r17 hands).

Cases come from gt_suite (same seeds, same offsets, kicks, holds and stress combinations); each runs one
teleop_sim_deploy_cube1.py process. Mapping of the DexGym domain factors: DexGym scales every geom friction, so a
friction factor f is the teleop hand friction 0.7 f (hand geoms have contact priority in both models); the mass
factor scales the cube mass and inertia. Actuator-gain corners are not run (the teleop hand gains are the
calibrated ones). Multi-starts lead the arms in to the start frame and place the cube at rest (DexGym starts them
with the reference velocities). Family "boundary" grows one deployment error at a time.

Per case: completion, failure step, loose (20 mm / 25 deg) and tight (10 mm / 15 deg) in-band fraction of the 934
trajectory controls, first loose deviation, rotation p50/p95, initial cube-hand penetration.

usage: host.sh scripts/bimanual_hoi_s0/cube1_gt/sim2sim_suite.py --actor A --output DIR [--workers 14]
       (source cube1_gt/env.sh first; GT=1 for ground-truth observations)
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEPLOY = REPO / "scripts/bimanual_hoi_s0/teleop_sim_deploy_cube1.py"
BRIDGE = Path("/home/ubuntu/dexgym/worktrees/cube1-single-traj/artifacts/cube1_v3/sim2sim_08500_20261212/build/"
              "libteleop_core_bridge.so")
HAND_FRICTION = float(os.environ.get("SIM2SIM_HAND_FRICTION", .7))  # nominal hand-cube friction (real palm: 0.22)
BANDS = {"loose": (20., 25.), "tight": (10., 15.)}
TRAJECTORY = 934


def load_gt_suite():
    spec = importlib.util.spec_from_file_location("gt_suite", HERE / "gt_suite.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def directions(seed, count=3):
    v = np.random.default_rng(seed).normal(size=(count, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def boundary_cases():
    """One deployment error at a time, growing until the policy fails ("level" is the magnitude)."""
    cases = []
    def add(group, level, args):
        cases.append(dict(group=group, level=level, args=[str(a) for a in args]))
    for mm in (6., 9., 12., 15.):
        for k, d in enumerate(directions(1)):
            add("start_offset_mm", mm, ["--cube-offset-mm", *(d * mm)])
    for deg in (8., 10., 12., 15.):
        for d in directions(2):
            add("start_rotation_deg", deg, ["--cube-rotvec-deg", *(d * deg)])
    for f in (.15, .18, .2, .25, .3, .35, .4):
        add("hand_friction", f, ["--hand-friction", f])
    for m in (.6, .7, .8, 1.2, 1.3, 1.5):
        add("cube_mass_scale", m, ["--cube-mass-scale", m])
    for k in (.6, .7, .85, 1.15, 1.3, 1.5):
        add("finger_kp_scale", k, ["--finger-kp-scale", k])
    for k in (.5, 2.):
        add("finger_kd_scale", k, ["--finger-kd-scale", k])
    for n in (1, 2, 3, 4, 5):
        add("finger_delay_ms", 20 * n, ["--finger-delay", n])
    for t in (.01, .02, .03, .04, .05, .06, .08):
        add("arm_delay_ms", 1000 * t, ["--arm-delay", t])
    for mm in (.5, 1., 2., 3.):
        for d in directions(3):
            add("base_calibration_mm", mm, ["--rbase-error-mm", *(d * mm)])
    for deg in (.25, .5, 1., 2.):
        for d in directions(4):
            add("base_calibration_deg", deg, ["--rbase-error-deg", *(d * deg)])
    for mm in (1., 2., 3., 5.):
        for d in directions(5):
            add("object_bias_mm", mm, ["--object-bias-mm", *(d * mm)])
    for deg in (1., 2., 3., 5.):
        for d in directions(6):
            add("object_bias_deg", deg, ["--object-bias-deg", *(d * deg)])
    for n in (1, 2, 3, 5, 8, 10):
        add("object_delay_ms", 20 * n, ["--object-delay", n])
    return cases


def student_cases():
    """Student-like excursions mid-trajectory: a lag (commands frozen) or a rigid push of both wrists off the reference
    for a few controls, then the policy has to recover ("level" is the magnitude)."""
    cases = []
    for step in (150, 400, 650):
        for k in (2, 4, 6, 10):
            cases.append(dict(group="lag_controls", level=k, args=["--freeze", json.dumps([dict(step=step, controls=k)])]))
        for i, mm in enumerate((5., 10., 15.)):
            d = directions(10 + step + i, 1)[0]
            cases.append(dict(group="push_mm", level=mm, args=["--push", json.dumps(
                [dict(step=step, controls=10, offset_mm=list(d * mm))])]))
        for i, deg in enumerate((5., 10., 15.)):
            d = directions(20 + step + i, 1)[0]
            cases.append(dict(group="push_deg", level=deg, args=["--push", json.dumps(
                [dict(step=step, controls=10, rotvec_deg=list(d * deg))])]))
    return cases


def takeover_matrix_cases():
    """Takeover along the whole trajectory: from 60 frames before each takeover frame (pregrasp), both wrists and the
    cube turn 20 or 30 degrees off over 15 controls, then the policy has to bring it back; also with the cube
    observed 4 or 10 controls (80 / 200 ms) late."""
    cases = []
    for frame in (100, 200, 300, 400, 500, 600, 650, 700, 800, 880):
        start = frame - 60
        for deg in (20., 30.):
            d = directions(frame + int(deg), 1)[0]
            step = frame - start + 10 - 15
            push = ["--pregrasp", "10", "--push", json.dumps([dict(step=step, controls=15, ramp=True, rotvec_deg=list(d * deg))])]
            for delay in (0, 4, 10):
                cases.append(dict(group=f"takeover_matrix_delay{delay}", level=deg, takeover_frame=frame, start=start,
                                  args=push + (["--object-delay", str(delay)] if delay else [])))
    return cases


def takeover_delay_cases():
    """The takeover cases at 20 and 30 degrees with the cube observed 4 controls (80 ms) late."""
    return [dict(c, group="takeover_delay_deg", args=c["args"] + ["--object-delay", "4"])
            for c in takeover_cases() if c["level"] >= 20]


def inhand_cases():
    """The F1 failure pattern: the cube sits a few degrees off inside the grasp shortly before the 640-650 phase,
    which turns it much further. Start at frame 620/630/640 (pregrasp) with the cube turned in the hand by "level"."""
    cases = []
    for start in (620, 630, 640):
        for deg in (6., 10., 14.):
            for i, d in enumerate(directions(start + int(deg), 2)):
                cases.append(dict(group="inhand_deg", level=deg, start=start, args=[
                    "--pregrasp", "10", "--cube-rotvec-deg", *map(str, d * deg)]))
    return cases


def slip_cases(start=560):
    """In-hand slips like the F1 student drift at 645-650: from frame 560 (pregrasp) the cube gets "level" rad/s of
    angular velocity about one axis at each of 5 controls ending at frame 625 or 645, then the policy recovers."""
    cases = []
    for frame in (625, 645):
        for rad in (1., 2., 3.):
            for i, d in enumerate(directions(frame + int(10 * rad), 2)):
                steps = range(frame - start + 10 - 5, frame - start + 10)
                cases.append(dict(group="slip_rad_s", level=rad, slip_frame=frame, start=start, args=[
                    "--pregrasp", "10", "--kicks", json.dumps([dict(step=k, linear_m_s=[0., 0., 0.],
                                                                    angular_rad_s=list(d * rad)) for k in steps])]))
    return cases


def takeover_cases(start=560):
    """Teacher takeover from a student that drifted: both wrists (and with them the cube) turn away from the
    reference about the goal cube, ramping over 15 controls up to "level" degrees and ending at the takeover frame;
    the cube is grasped from frame 560 (pregrasp) at the nominal friction."""
    cases = []
    for frame in (615, 635, 655, 665):
        for deg in (10., 20., 30.):
            for i, d in enumerate(directions(frame + int(deg), 2)):
                step = frame - start + 10 - 15  # the start hold spends 10 controls
                cases.append(dict(group="takeover_deg", level=deg, takeover_frame=frame, start=start, args=[
                    "--pregrasp", "10", "--push", json.dumps([dict(step=step, controls=15, ramp=True,
                                                                  rotvec_deg=list(d * deg))])]))
    return cases


def build(families):
    gs = load_gt_suite()
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene

    scene = open_cube1_scene(os.environ["LIBRARY"], os.environ["CLIP"], None, os.environ["Q"])
    cases = [c for c in gs.build_cases(scene, families) if c["group"] != "corner_actuator"]
    if "boundary" in families:
        cases += boundary_cases()
    if "student" in families:
        cases += student_cases()
    if "takeover" in families:
        cases += takeover_cases()
    if "inhand" in families:
        cases += inhand_cases()
    if "slip" in families:
        cases += slip_cases()
    if "takeover_matrix" in families:
        cases += takeover_matrix_cases()
    if "takeover_delay" in families:
        cases += takeover_delay_cases()
    if "lowfriction" in families:  # measured real palm-cube friction 0.20-0.26 (tilt test, 2026-12-17)
        for f in (.2, .25, .3):
            for start in (0, 150, 325, 500, 625, 800):
                cases.append(dict(group=f"low_friction={f:g}", start=start, args=["--hand-friction", str(f)]))
    if "lowfriction_dense" in families:  # low friction from every 50th frame; run with SIM2SIM_EXTRA="--pregrasp 10"
        for f in (.2, .22):
            for start in range(0, 900, 50):
                cases.append(dict(group=f"low_friction_dense={f:g}", start=start, args=["--hand-friction", str(f)]))
    for index, case in enumerate(cases):
        case["index"] = index
        case.pop("pose", None)
    return cases


def arguments(case):
    out = []
    if case.get("offset_mm") is not None:
        out += ["--cube-offset-mm", *map(str, case["offset_mm"]), "--cube-rotvec-deg", *map(str, case["rotvec_deg"])]
    if case.get("start"):
        out += ["--start-frame", str(case["start"])]
    if case.get("args"):
        return out + case["args"]
    friction, mass = (case.get("domain") or (1., 1., 1., 1.))[:2]
    out += ["--hand-friction", f"{HAND_FRICTION * friction:.4f}", "--cube-mass-scale", str(mass)]
    if case.get("hold"):
        out += ["--hold", str(case["hold"])]
    if case.get("kicks"):
        out += ["--kicks", json.dumps(case["kicks"])]
    return out


def run(case, actor, output):
    out = output / "cases" / f'{case["index"]:03d}'
    if not (out / "summary.json").exists():
        command = ["bash", str(REPO / "scripts/supermimic/host.sh"), str(DEPLOY), str(actor), str(out),
                   "--bridge-lib", str(BRIDGE), "--qualification", os.environ["Q"], "--after-failure", "0",
                   *arguments(case), *os.environ.get("SIM2SIM_EXTRA", "").split()]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "run.log", "w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=REPO)
    if not (out / "summary.json").exists():
        return dict(case, complete=False, error=(out / "run.log").read_text()[-400:])
    summary = json.loads((out / "summary.json").read_text())
    trace = np.load(out / "trace.npz")
    hold = int(case.get("hold", 0))
    frame, position, rotation = trace["frame"], trace["object_position_mm"], trace["object_rotation_deg"]
    failure = summary["failure_frame"]
    keep = frame <= (failure if failure is not None else frame.max())
    frame, position, rotation = frame[keep], position[keep], rotation[keep]
    progress = frame - hold
    row = dict({k: v for k, v in case.items() if k != "kicks"}, kicks=len(case.get("kicks", ())),
               complete=bool(failure is None and summary["last_frame"] == summary["frames"] - 1),
               failure_step=None if failure is None else int(failure - hold), end_step=int(progress.max()),
               rotation_deg_p50=float(np.percentile(rotation, 50)), rotation_deg_p95=float(np.percentile(rotation, 95)),
               position_mm_p50=float(np.percentile(position, 50)), position_mm_p95=float(np.percentile(position, 95)),
               initial_penetration_mm=summary["initial_penetration_mm"],
               controller_stop=summary["field_controller"]["stop_at_control"])
    for name, (p_mm, r_deg) in BANDS.items():
        ok = (position <= p_mm) & (rotation <= r_deg)
        row[f"ok_{name}_fraction"] = float((ok & (progress >= 0)).sum() / (TRAJECTORY - case.get("start", 0)))
        bad = np.flatnonzero(~ok & (progress >= 0))
        row[f"first_deviation_{name}"] = int(progress[bad[0]]) if len(bad) else None
    return row


def summarize(rows):
    def stats(g):
        return dict(cases=len(g), complete=sum(r["complete"] for r in g),
                    ok_loose_fraction_mean=round(float(np.mean([r.get("ok_loose_fraction", 0) for r in g])), 4),
                    ok_tight_fraction_mean=round(float(np.mean([r.get("ok_tight_fraction", 0) for r in g])), 4),
                    rotation_deg_p50_median=round(float(np.median([r.get("rotation_deg_p50", np.nan) for r in g])), 2),
                    failures=sorted(r["failure_step"] for r in g if r.get("failure_step") is not None),
                    errors=sum("error" in r for r in g))
    for r in rows:
        if "level" in r:
            r["group_level"] = f'{r["group"]}={r["level"]:g}'
    key = lambda r: r.get("group_level", r["group"])
    groups = {group: stats([r for r in rows if key(r) == group]) for group in dict.fromkeys(key(r) for r in rows)}
    return dict(total=stats(rows), groups=groups)
    groups = {group: stats([r for r in rows if r["group"] == group]) for group in dict.fromkeys(r["group"] for r in rows)}
    return dict(total=stats(rows), groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--families", nargs="+", default=["nominal", "offset", "hold", "corner", "kick",
                                                                "offset_hard", "kick_hard", "corner_wide", "stress"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = build(args.families)
    (args.output / "case_list.json").write_text(json.dumps(cases))
    began = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda c: run(c, args.actor.resolve(), args.output.resolve()), cases))
    summary = summarize(rows)
    summary.update(actor=str(args.actor), ground_truth_observation=os.environ.get("DEXGYM_GT_OBS") == "1",
                   wall_seconds=round(time.time() - began, 1))
    (args.output / "cases.json").write_text(json.dumps(rows))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
