"""Run actual CPU or Warp candidate-task regressions on verified Train frames."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import mujoco
import torch

from ..p02.model import RobotModel
from ..v1.task.physics import ServoProfile, signature
from ..v1.task.scale_preflight import MODEL_MANIFEST, validate_assets
from .formal_catalog import load_catalog
from .formal_physics import (NativeSampledGeometry, SampledCpuServo, SampledProjection,
                             add_simulation_tolerance_argument, build_command)
from .formal_task import FRAME_DIM, OBS_DIM, FormalResidualTask
from .reference import sha256_file


@torch.no_grad()
def run(args):
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda:
        from ..v1.task.warp import WarpServo
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    model = RobotModel(args.model)
    profile = ServoProfile()
    model_identity = signature(model, profile)
    validate_assets(model_identity, MODEL_MANIFEST)
    catalog, manifest = load_catalog(args.catalog, device, split="Train")
    if list(model.names) != manifest["joint_names"]:
        raise ValueError("Catalog joint names do not match the signed robot")
    geometry = NativeSampledGeometry(model, args.library, args.workers)
    limit = args.max_penetration_mm
    guard = SampledProjection(model, device, geometry, max_penetration_mm=limit)

    initial = catalog.fit_pool[torch.linspace(0, len(catalog.fit_pool) - 1, args.envs, device=device).long()]
    lanes = torch.arange(args.envs, device=device)
    q = catalog.frames.nominal[initial]
    valid = torch.ones(args.envs, dtype=torch.bool, device=device)
    gap, legal = geometry(q, valid, static=True, max_depth_m=guard.max_depth_m)
    if not legal.all():
        raise RuntimeError(f"{int((~legal).sum())} matched Train starts failed the exact static pose envelope")
    native = guard.sweep
    subset = q[: min(len(q), 64)].cpu().numpy()
    def reference_gap(pose):
        value = native.pose_gap(pose)
        if limit is not None:
            mujoco.mj_comPos(model.model, native.data)
            mujoco.mj_collision(model.model, native.data)
            value = min(value, min((c.dist for c in native.data.contact), default=value))
        return value
    expected = torch.tensor([reference_gap(pose) for pose in subset], device=device)
    if not torch.allclose(expected.float(), gap[:len(expected)], atol=2e-6, rtol=0):
        raise RuntimeError("Batched native distances diverged from same-model MuJoCo narrow phase")
    bad = q[:1].clone()
    bad[:, 2] = torch.nan
    bad_gap, possible = geometry(bad, valid[:1], static=True, max_depth_m=guard.max_depth_m)
    if possible.any() or torch.isfinite(bad_gap).any():
        raise AssertionError("Nonfinite negative control acquired safety permission")

    backend = (WarpServo(model, args.envs, profile) if cuda else
               SampledCpuServo(model, args.envs, profile, max_penetration_mm=limit))
    task = FormalResidualTask(model, backend, guard, calibration=manifest["calibration"])
    zero = torch.zeros_like(q)
    task.reset(lanes, q, zero)
    total = 0
    total_substeps = 0
    active = valid
    trace = []
    began = perf_counter()
    for tick in range(args.ticks):
        if not active.all():
            dead = lanes[~active]
            task.reset(dead, q[dead], zero[dead])
        goal = catalog.target(initial + tick)
        obs = task.observe(goal)
        if obs.dtype != torch.float32 or obs.shape != (args.envs, OBS_DIM) or not torch.isfinite(obs).all():
            raise RuntimeError("Invalid compact causal observation")
        if not tick and obs[:, :-FRAME_DIM].count_nonzero():
            raise RuntimeError("Reset exposed pre-episode history")
        result = task.step(zero)
        active = ~result.terminated
        counts = {"planned_transitions": args.envs, "actual_transitions": int((result.substeps > 0).sum()),
                  "actual_substeps": int(result.substeps.sum()), "accepted_transitions": int(result.valid.sum()),
                  "hard_stops": int(result.safety_failure.sum()), "hold": int(result.fallback.sum()),
                  "minimum_gap_m": float(result.minimum_gap_m.min()),
                  "max_measured_contact_depth_m": float(result.contact_depth_m.max())}
        total += counts["actual_transitions"]
        total_substeps += counts["actual_substeps"]
        trace.append(counts)
        print(json.dumps({"stage": "REAL_TRAIN_CLIP", "device": str(device), "envs": args.envs,
                          "tick": tick + 1, **counts}), flush=True)
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - began

    near = q[:1].clone()
    near[:, 3] = guard.bounds[3, 1] - .01
    farther = near.clone()
    farther[:, 3] = guard.bounds[3, 1] - .14
    steady = zero[:1]
    outward = steady.clone()
    outward[:, 3] = .5
    def risk(pose, velocity):
        return task.continuability(torch.cat((pose, velocity), -1), pose, pose, steady)
    near_margin, toward = risk(near, outward)
    _, away = risk(near, -outward)
    far_margin, _ = risk(farther, outward)
    if not (near_margin > far_margin).all() or not (toward > away).all():
        raise RuntimeError("Motion continuability reward did not distinguish directional risk and margin")

    return {
        "evidence_kind": "ACTUAL_MUJOCO", "scope": "FORMAL_CONFIGURATION_BOOTSTRAP_TEST",
        "device": str(device), "envs": args.envs, "ticks": args.ticks, "observation_dim": OBS_DIM,
        "max_penetration_mm": limit,
        "geometry_worker_count": args.workers, "frame_manifest": sha256_file(args.catalog / "manifest.json"),
        "geometry_library_sha256": sha256_file(args.library),
        "engine_model": model_identity, "signed_pose_distance_parity_rows": len(subset),
        "nonfinite_pose_negative_control": True, "causal_padding_at_reset": True, "directional_risk_test": True,
        "actual_transitions": total, "actual_substeps": total_substeps, "seconds": elapsed,
        "actual_transitions_per_s": total / elapsed, "steps": trace,
        "peak_torch_allocated_MiB": torch.cuda.max_memory_allocated(device) / (2**20) if cuda else None,
        "cuda_free_MiB_after_measured_run": torch.cuda.mem_get_info(device)[0] / (2**20) if cuda else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--envs", type=int, required=True)
    parser.add_argument("--ticks", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    add_simulation_tolerance_argument(parser)
    args = parser.parse_args()
    if not 1 <= args.envs <= 4096 or not 1 <= args.ticks <= 10:
        parser.error("Use 1–4096 real environments and 1–10 real Train control ticks")
    if not args.library.exists():
        subprocess.run(build_command(args.library.parent, args.library.name), check=True)
    result = run(args)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
