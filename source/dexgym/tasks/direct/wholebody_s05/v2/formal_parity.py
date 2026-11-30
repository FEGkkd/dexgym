"""Matched CPU/Warp verification for the compact task on real Train clips."""

import argparse
import json
from pathlib import Path

import torch

from ..p02.model import RobotModel
from ..v1.task.physics import ServoProfile
from ..v1.task.parity import FREE_RESPONSE_LIMITS
from ..v1.task.warp import WarpServo
from .formal_catalog import load_catalog
from .formal_physics import NativeSampledGeometry, SampledCpuServo, SampledProjection, add_simulation_tolerance_argument
from .formal_task import FormalResidualTask, OBS_DIM
from .reference import sha256_file


@torch.no_grad()
def run(robot, catalog_dir, library, workers, *, max_penetration_mm=None):
    profile = ServoProfile()
    geometry = NativeSampledGeometry(robot, library, workers)
    N = 8

    def trace(device, mode, request_residual=False, source_index=0):
        catalog, manifest = load_catalog(catalog_dir, device, split="Train")
        guard = SampledProjection(robot, device, geometry, max_penetration_mm=max_penetration_mm)
        backend = (SampledCpuServo(robot, N, profile, max_penetration_mm=max_penetration_mm)
                   if device == "cpu" else WarpServo(robot, N, profile))
        task = FormalResidualTask(robot, backend, guard, calibration=manifest["calibration"], mode=mode)
        starts = catalog.fit_pool[torch.linspace(source_index, len(catalog.fit_pool) - 1, N, device=device).long()]
        q = catalog.frames.nominal[starts]
        task.reset(torch.arange(N, device=device), q, torch.zeros_like(q))
        steps = []
        for tick in range(4):
            goal = catalog.target(starts + tick)
            observation = task.observe(goal)
            if observation.shape != (N, OBS_DIM):
                raise ValueError("Mismatched compact observation")
            action = torch.zeros_like(q)
            if request_residual:
                # Each physical lane is unchanged under a B0 channel mask.
                action[:, tick * 13 % 54] = .14
            result = task.step(action)
            if not result.full_step.all() or not result.valid.all() or result.events.any():
                raise RuntimeError("A matched parity lane did not complete a legal interval")
            q_final, qd_final = result.x1_pre_reset.split(54, dim=-1)
            steps.append(dict(q_rad=q_final.cpu(), qd_rad_s=qd_final.cpu(), reward=result.reward.cpu(),
                              tip_m=task.geometry(q_final).tips.cpu(), issued=result.c.cpu(), servo_rad=result.s_next.cpu(),
                              observation=observation.cpu(), minimum_gap=result.minimum_gap_m.cpu()))
        return steps

    native = trace("cpu", "B0", True)
    no_residual = trace("cpu", "B54")
    gpu = trace("cuda:0", "B54")
    zero_exact = all(torch.equal(a[k], b[k]) for a, b in zip(native, no_residual, strict=True) for k in a)
    error = {k: max(float((a[k] - b[k]).abs().max()) for a, b in zip(native, gpu, strict=True))
             for k in native[0]}
    error["tip_m"] = max(float((a["tip_m"] - b["tip_m"]).norm(dim=-1).max())
                         for a, b in zip(native, gpu, strict=True))
    checks = {"B0_mask_equals_zero_B54": zero_exact, "issued_rad": error["issued"] <= 1e-6,
              "servo_rad": error["servo_rad"] <= 2e-6,
              "position": error["q_rad"] <= FREE_RESPONSE_LIMITS["q_rad"],
              "velocity": error["qd_rad_s"] <= FREE_RESPONSE_LIMITS["qd_rad_s"],
              "fingertip": error["tip_m"] <= FREE_RESPONSE_LIMITS["tip_m"],
              "compact_observation": error["observation"] <= .01,
              "gap_m": error["minimum_gap"] <= 1e-4, "reward": error["reward"] <= .005}
    return dict(evidence_kind="ACTUAL_MUJOCO_CPU_WARP_PAIRED", paired_intervals=N * 4,
                geometry_library_sha256=sha256_file(library),
                max_penetration_mm=max_penetration_mm, obs_dim=OBS_DIM,
                max_absolute_differences=error, checks=checks, passed=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "catalog", "library", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    add_simulation_tolerance_argument(parser)
    args = parser.parse_args()
    result = run(RobotModel(args.model), args.catalog, args.library, args.workers,
                 max_penetration_mm=args.max_penetration_mm)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
