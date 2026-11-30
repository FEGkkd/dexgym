"""Check static drift and false settling on signed Train-only C0 witnesses."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from ..p02.model import RobotModel
from ..v1.learning.qualification import HORIZON, compare, scalar_metrics
from ..v1.learning.train import json_file
from ..v1.rmb.schema import TICK_NS
from ..v1.task.physics import ServoProfile, signature
from ..v1.task.warp import WarpServo
from .formal_c0_comparison import checkpoints, select_sources
from .formal_catalog import load_catalog, read_json
from .formal_physics import NativeSampledGeometry, SampledProjection, add_simulation_tolerance_argument
from .formal_task import FormalResidualTask
from .formal_train import sha


SETTLE_TICKS = 10
MINIMUM_SUPPORT = 128


@torch.no_grad()
def held_states(task, catalog, starts, *, initial_velocity=None, settle=SETTLE_TICKS):
    goal = catalog.target(starts)
    q = goal.nominal
    zero = torch.zeros_like(q)
    task.reset(torch.arange(len(q), device=q.device), q, zero if initial_velocity is None else initial_velocity)
    trace = {"state": [], "issued": [], "effective": [], "full": [], "eligible": []}
    for step in range(settle + HORIZON):
        goal_at_tick = goal._replace(tick_ns=goal.tick_ns + TICK_NS * step, nominal_velocity=zero)
        if step == settle:
            initial, servo = task.physics.state().clone(), task.physics.servo().clone()
        task.observe(goal_at_tick)
        tr = task.step(zero)
        if step >= settle:
            for k, v in zip(trace, (tr.x1_pre_reset, tr.c, tr.u, tr.full_step, tr.valid), strict=True):
                trace[k].append(v)
    return initial, servo, {k: torch.stack(v) for k, v in trace.items()}


@torch.no_grad()
def score(task, model, initial, servo, trace, target_tips):
    prediction = compare(task, model, initial, servo, trace)["wm"]
    def tips(value):
        return task.geometry(value[..., :54].flatten(0, 1)).tips.view(*value.shape[:2], 2, 5, 3)
    actual = tips(torch.cat((initial[None], trace["state"]), 0))
    estimated = tips(torch.cat((initial[None], prediction), 0))
    rates_actual = (actual.diff(dim=0).norm(dim=-1) / .02).square().mean((0, 2, 3)).sqrt()
    rates_model = (estimated.diff(dim=0).norm(dim=-1) / .02).square().mean((0, 2, 3)).sqrt()
    eligible = (trace["full"] & trace["eligible"]).all(0) & torch.isfinite(estimated).flatten(2).all((0, 2))
    stationary = eligible & (rates_actual <= .001)
    moving = eligible & (rates_actual >= .005)
    separation = (estimated - actual).norm(dim=-1).amax((0, 2, 3)) * 1000
    score = scalar_metrics(separation[stationary])
    false_still = (rates_model[moving] <= .001).sum()
    actual_error = (actual[-1] - target_tips).norm(dim=-1).flatten(1).amax(-1)
    predicted_error = (estimated[-1] - target_tips).norm(dim=-1).flatten(1).amax(-1)
    off_target = eligible & (actual_error > .005)
    false_on_target = off_target & (predicted_error <= .003)
    return {
        "planned": len(eligible), "completed": int(eligible.sum()), "stationary": int(stationary.sum()),
        "moving": int(moving.sum()), "stationary_tip_drift_mm": score,
        "false_still_fraction": int(false_still) / int(moving.sum()) if moving.any() else None,
        "actual_off_target": int(off_target.sum()), "false_on_target": int(false_on_target.sum()),
    }


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("model", "catalog", "library", "output", "checkpoint"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--dynamic-trace", required=True, type=Path)
    cli.add_argument("--workers", type=int, default=8)
    add_simulation_tolerance_argument(cli)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    provenance = read_json(args.catalog / "manifest.json")
    roots = sorted(r["root"] for r in provenance["roots"] if r["frozen_five_frames"] >= 1000)[-2:]
    catalog, metadata = load_catalog(args.catalog, "cuda:0", split="Train", holdout_roots=roots)
    robot = RobotModel(args.model)
    profile = ServoProfile()
    if signature(robot, profile)["sha256"] != metadata["servo_signature_sha256"]:
        raise ValueError("Wrong signed Servo profile")
    starts = select_sources(catalog, 256)
    guard = SampledProjection(robot, "cuda:0", NativeSampledGeometry(robot, args.library, args.workers),
                              max_penetration_mm=args.max_penetration_mm)
    task = FormalResidualTask(robot, WarpServo(robot, len(starts), profile), guard, calibration=metadata["calibration"])
    _, _, digest, evidence, wm = next(checkpoints([args.checkpoint], robot, task))
    if evidence["train_catalog"] != sha(args.catalog / "manifest.json") or evidence["train_wm_holdout"] != roots:
        raise ValueError("Checkpoint uses a different holdout scope")
    z, aux, trace = held_states(task, catalog, starts)
    target_tips = task.geometry(catalog.frames.nominal[starts]).tips
    stationary = score(task, wm, z, aux, trace, target_tips)
    velocity = catalog.frames.nominal_velocity[starts].clamp(-.7 * guard.max_step / .02, .7 * guard.max_step / .02)
    moving_initial, moving_servo, moving_trace = held_states(task, catalog, starts, initial_velocity=velocity, settle=0)
    moving = score(task, wm, moving_initial, moving_servo, moving_trace, target_tips)
    pass_static = (
        stationary["stationary"] >= MINIMUM_SUPPORT and stationary["stationary_tip_drift_mm"]["p95"] <= 2.
        and moving["moving"] >= MINIMUM_SUPPORT and moving["false_still_fraction"] <= .05
    )
    off_target = stationary["actual_off_target"] + moving["actual_off_target"]
    false_on_target = stationary["false_on_target"] + moving["false_on_target"]
    false_target_fraction = false_on_target / off_target if off_target else None
    json_file(args.output, {
        "scope": "C0_STATIC_AND_DYNAMIC_SETTLING_DIAGNOSTIC",
        "max_penetration_mm": args.max_penetration_mm,
        "checkpoint_sha256": digest, "associated_dynamic_trace_sha256": sha(args.dynamic_trace),
        "holdout_roots": roots, "stationary": stationary, "moving_under_fixed_target": moving,
        "moving_fixture": "Clipped nominal qd at legal initial pose; both rollouts hold the initial target",
        "static_check_pass": pass_static, "false_on_target_fraction": false_target_fraction,
        "false_on_target_check_pass": false_target_fraction is not None and false_target_fraction <= .05,
        "full_qualification": False,
    })


if __name__ == "__main__":
    main()
