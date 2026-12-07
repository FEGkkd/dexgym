"""Measure the V1-G zero-residual survival floor and 26 depth windows."""

import argparse
from dataclasses import asdict
from pathlib import Path
import json
import subprocess

import numpy as np

from ..physics.wrist_control import SUBSTEPS
from ..ppo_evaluate import physical_case
from ..reference.replay import zero_residual_replay
from .evaluate import write_json
from .remote_online import open_scene
from .v1g_contract import ACTION_SCALES, REWARD_CONFIG, TERMINATION_CONFIG
from .v1g_evaluate import _make_env

WINDOW_STARTS = tuple(range(0, 1001, 40))
WINDOW_SIZE = 200


def depth_rates(depth):
    d = np.asarray(depth, dtype=np.float64)
    if not np.isfinite(d).all():
        raise ValueError("Penetration trace contains a nonfinite value")
    counts = [int(np.count_nonzero(d > limit)) for limit in (3., 5.)]
    return dict(observed=int(d.size), peak_mm=float(d.max()) if d.size else None,
                count_gt3mm=counts[0], count_gt5mm=counts[1],
                fraction_gt3mm=counts[0] / d.size if d.size else None,
                fraction_gt5mm=counts[1] / d.size if d.size else None)


def raw_window(physics, reference, start, horizon):
    depth = []

    def capture(source, row):
        if not row["physics_substeps"]:
            return
        report = source.read_contacts()
        contacts = (hit for worlds in report.substeps for hit in worlds[0]
                    if hit.object_geom is not None and hit.hand_side is not None)
        depth.append(1000. * max((-float(hit.distance) for hit in contacts), default=0.))
        depth[-1] = max(0., depth[-1])

    replay = zero_residual_replay(physics, reference, start=start, horizon=horizon, on_frame=capture)
    result = replay.report
    completed = result["completed_control_intervals"]
    if len(depth) != completed:
        raise RuntimeError("Measured depth count differs from solved intervals")
    return dict(start=start, requested=horizon, completed=completed, status=result["status"],
                error=result["solver_error"], audit=result["solver_object_witness"],
                first_sustained_drop=result["first_sustained_drop_index"],
                first_sustained_position_error=result["first_sustained_position_error_index"],
                first_sustained_rotation_error=result["first_sustained_rotation_error_index"],
                penetration=depth_rates(depth), hand_object_peak_mm=depth)


def measure(args):
    asset, model, reference, starts = open_scene(args.reference, args.qualification)
    horizon = reference.control_intervals
    env = _make_env(model, reference, starts, args.device, horizon,
                    reward_config=REWARD_CONFIG, action_config=ACTION_SCALES)
    trace, official, _ = physical_case(env, 0, horizon, actor=None)
    depths = trace.get("penetration_m", np.empty((0, 3)))[:, 0] * 1000
    official["penetration"] = depth_rates(depths)
    official["hand_object_peak_mm"] = depths.tolist()
    official["physics_substeps_per_control"] = SUBSTEPS
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / f"{args.backend}_frame0_tracking.npz", **trace)
    del env
    if args.backend == "native":
        from ..physics.native import NativePhysics

        physics = NativePhysics(model)
    else:
        from ..physics.warp import WarpPhysics

        physics = WarpPhysics(model, device=args.device)
    record = dict(backend=args.backend, code_commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(), reference_sha256=reference.sha256,
        asset_id=asset.asset_id, collision_parts=asset.collision_geom_count, gravity_g=1.,
        termination=asdict(TERMINATION_CONFIG), action=asdict(ACTION_SCALES),
        full=official, direct_reference_frame0=None, windows=[],
        depth_definition="hand-object maximum over the ten physical solver substeps",
        status="RUNNING", planned_windows=len(WINDOW_STARTS))
    path = args.output / f"zero_residual_{args.backend}.json"
    write_json(path, record)
    print(f"{args.backend} V1-G first frame solved {official['observed_control_intervals']} controls", flush=True)
    record["direct_reference_frame0"] = raw_window(physics, reference, 0, horizon)
    write_json(path, record)
    for start in WINDOW_STARTS:
        row = raw_window(physics, reference, start, WINDOW_SIZE)
        record["windows"].append(dict(row, rsi_qualified=start in starts))
        write_json(path, record)
        print(f"{args.backend} direct window {start} solved {row['completed']} controls", flush=True)
    record["window_penetration"] = depth_rates(
        [d for row in record["windows"] for d in row["hand_object_peak_mm"]])
    record["status"] = "COMPLETE" if (
        all(row["status"] == "EXECUTED" for row in record["windows"])
        and official["observed_control_intervals"] > 0 and not official["numerical_failure"]
        and not (official["failure"] or {}).get("overflow", False)) else "MEASUREMENT_ERROR"
    write_json(path, record)
    return int(record["status"] != "COMPLETE")


def combine(output):
    records = {name: json.loads((output / f"zero_residual_{name}.json").read_text())
               for name in ("native", "warp")}
    identity = {(row["code_commit"], row["reference_sha256"], row["asset_id"]) for row in records.values()}
    if len(identity) != 1 or any(row["status"] != "COMPLETE" for row in records.values()):
        raise ValueError("Both completed backends must share one code and asset identity")
    report = dict(status="COMPLETE", window_starts=list(WINDOW_STARTS), window_controls=WINDOW_SIZE,
                  baselines={name: row["full"]["observed_control_intervals"] for name, row in records.items()},
                  backends=records,
                  survival_basis="V1-G TrackingEnv with a 52D zero action, no auto-reset",
                  window_basis="Direct reference commands, followed for 200 controls after a single reset")
    write_json(output / "zero_residual_floor.json", report)
    print(report["baselines"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("native", "warp", "combine"), required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.backend == "combine":
        combine(args.output)
        return 0
    if args.reference is None or args.qualification is None:
        parser.error("--reference and --qualification are required for a physical run")
    args.device = "cpu" if args.backend == "native" else "cuda:0"
    return measure(args)


if __name__ == "__main__":
    raise SystemExit(main())
