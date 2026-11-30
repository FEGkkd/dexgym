"""Independent same-input physical witnesses for frozen C0 checkpoints."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from .....algorithms.supermimic.dex_reference.networks import WorldModel
from ..p02.model import RobotModel
from ..v1.learning.qualification import (HORIZON, LIMITS, REPORT_STEPS, actual_pair, compare,
                                         summarize)
from ..v1.learning.train import json_file
from ..v1.rmb.schema import TICK_NS
from ..v1.task.physics import ServoProfile, signature
from ..v1.task.warp import WarpServo
from .formal_catalog import load_catalog, read_json
from .formal_learning import DirectPhysicalCodec, TASK_ID
from .formal_physics import NativeSampledGeometry, SampledProjection, add_simulation_tolerance_argument
from .formal_task import FormalResidualTask
from .formal_train import config, sha


def checkpoints(paths, robot, task):
    first = task.sim_context.shape[-1]
    cfg = config()
    for f in paths:
        result = torch.load(f, map_location="cuda:0", weights_only=False)
        lineage = result["reset_sampler"]["catalog_and_model_evidence"]
        if (lineage["model"] != sha(robot.path) or result["task_id"] != TASK_ID
                or result["config"]["wm_hidden"] != cfg.wm_hidden):
            raise ValueError("Checkpoint is not from the same signed compact task/model")
        wm = WorldModel(162 + first, 13, DirectPhysicalCodec(), 54,
                        [.001] * 54 + [.01] * 54, cfg.wm_hidden, cfg.amp,
                        control_error_features=True, predict_contact_depth=True).cuda()
        wm.load_state_dict(result["modules"]["wm"])
        yield f.name, result["iteration"], sha(f), lineage, wm.eval()


def select_sources(catalog, n, *, min_intervals=None):
    starts = []
    pool = catalog.holdout_pool
    if min_intervals is not None:
        pool = pool[catalog.remaining[pool] >= min_intervals]
    for root in catalog.holdout_ids:
        eligible = pool[catalog.source[pool] == root]
        if len(eligible) < n:
            raise ValueError("Insufficient holdout root support for a fixed unique cohort")
        starts.append(eligible[torch.linspace(0, len(eligible) - 1, n, device=eligible.device).long()])
    return torch.cat(starts)


def actions(starts, generator):
    settings = torch.rand((3, len(starts), 54), device="cuda", generator=generator)
    mask = settings[0] <= .3
    pulse = chosen_sign(settings[1]) * (.08 + .16 * settings[2]) * mask
    zero = torch.zeros_like(pulse)
    return torch.stack((zero, pulse, pulse, pulse / 2, zero, -pulse / 2, -pulse, zero))


def chosen_sign(values):
    return torch.where(values < .5, -1., 1.)


def evaluate_fixed(task, model, initial, servo, trace):
    simulations = compare(task, model, initial, servo, trace)
    scores = summarize(task.geometry, {**trace, **simulations})
    axis = {}
    for h in REPORT_STEPS:
        states = simulations["wm"][h - 1]
        valid = trace["eligible"][:h].all(0) & trace["full"][:h].all(0)
        target = trace["state"][h - 1]
        delta = (states[:, 54:] - target[:, 54:]).abs()
        axis[str(h)] = torch.quantile(delta[valid], .95, dim=0).tolist() if valid.any() else None
    return scores, axis


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("model", "catalog", "library", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    cli.add_argument("--workers", type=int, default=8)
    add_simulation_tolerance_argument(cli)
    args = cli.parse_args()
    raw_path = args.output.with_suffix(".npz")
    if args.output.exists() or raw_path.exists():
        raise FileExistsError(args.output)
    provenance = read_json(args.catalog / "manifest.json")
    roots = sorted(r["root"] for r in provenance["roots"] if r["frozen_five_frames"] >= 1000)[-2:]
    catalog, source = load_catalog(args.catalog, "cuda:0", split="Train", holdout_roots=roots)
    robot = RobotModel(args.model)
    profile = ServoProfile()
    if signature(robot, profile)["sha256"] != source["servo_signature_sha256"]:
        raise ValueError("Qualification must use the archived Servo model identity")
    guard = SampledProjection(robot, "cuda:0", NativeSampledGeometry(robot, args.library, args.workers),
                              max_penetration_mm=args.max_penetration_mm)
    starts = select_sources(catalog, 256)
    backend = WarpServo(robot, len(starts), profile)
    task = FormalResidualTask(robot, backend, guard, calibration=source["calibration"], mode="B54")
    generator = torch.Generator(device="cuda").manual_seed(27017)
    request = actions(starts, generator)
    z, servo, trace = actual_pair(task, catalog, starts, request)
    with raw_path.open("xb") as f:
        np.savez_compressed(f, **{name: value.detach().cpu().numpy() for name, value in {
            **trace, "reference_cursor": starts, "requested_residual": request,
            "initial": z, "initial_servo": servo}.items()})
    result = {
        "scope": "SAME_ACTUAL_PHYSICS_COMMANDS_FROZEN_TRAIN_HOLDOUT",
        "max_penetration_mm": args.max_penetration_mm,
        "source_roots": roots, "planned_starts": len(starts), "seed": 27017, "horizon": HORIZON,
        "world_model_full_technical_qualification": False, "named_joints": list(robot.names), "checkpoints": {},
        "catalog_sha256": sha(args.catalog / "manifest.json"),
        "physical_trace_sha256": sha(raw_path),
    }
    for name, completed, digest, scope, model in checkpoints(args.checkpoints, robot, task):
        if scope["train_catalog"] != result["catalog_sha256"] or list(scope["train_wm_holdout"]) != roots:
            raise ValueError("Checkpoint Train holdout roles differ from the physical witness")
        numeric, axis = evaluate_fixed(task, model, z, servo, trace)
        result["checkpoints"][name] = {
            "outer_iterations": completed, "sha256": digest, "paired_numeric": numeric,
            "per_axis_qd_p95_rad_s": axis, "numeric_gates": LIMITS,
        }
    json_file(args.output, result)
    print(f"Evidence SHA256 {sha(args.output)}", flush=True)


if __name__ == "__main__":
    main()
