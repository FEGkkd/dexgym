"""Measure matched MuJoCo finite differences against C0 World Model derivatives."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from ..p02.model import RobotModel
from ..v1.learning.qualification import REPORT_STEPS, actual_pair
from ..v1.learning.train import json_file
from ..v1.task.physics import ServoProfile, signature
from ..v1.task.warp import WarpServo
from .formal_c0_comparison import checkpoints, select_sources
from .formal_catalog import load_catalog, read_json
from .formal_physics import NativeSampledGeometry, SampledProjection
from .formal_task import FormalResidualTask
from .formal_train import sha


CASES_PER_AXIS = 64
AXES_PER_BATCH = 6
ACTION_EPSILON = .05
HORIZON = 8


@torch.no_grad()
def measured_pairs(task, catalog, starts, first_axis, count, pulse_ticks):
    samples = starts.repeat(count, 2).reshape(-1)
    same_tick = torch.arange(first_axis, first_axis + count, device=samples.device)
    indices = same_tick.repeat_interleave(2 * CASES_PER_AXIS)
    action = task.previous_issued.new_zeros((HORIZON, len(samples), 54))
    sign = torch.tensor([1., -1.], device=samples.device).repeat_interleave(CASES_PER_AXIS).repeat(count)
    action[:pulse_ticks, torch.arange(len(samples), device=samples.device), indices] = ACTION_EPSILON * sign
    state, servo, trace = actual_pair(task, catalog, samples, action)
    _, _, repeated = actual_pair(task, catalog, samples, action)
    trace["probe_repeat_state"] = repeated["state"]
    trace["probe_repeat_delta"] = (trace["state"] - repeated["state"]).abs()
    trace["unprojected"] = (trace["issued"] - trace["nominal"] - action * task.guard.scale).abs().amax(-1) <= 1e-5
    return indices, state, servo, trace


def compare_gradient(task, wm, state, servo, trace, indices, count):
    def paired(value):
        return value.reshape(*value.shape[:1], count, 2, CASES_PER_AXIS, *value.shape[2:])

    command = paired(trace["issued"])
    center = ((command[:, :, 0] + command[:, :, 1]) / 2).reshape(HORIZON, -1, 54)
    direction = ((command[:, :, 0] - command[:, :, 1]) / 2).reshape(HORIZON, -1, 54)
    measured = paired(trace["state"])
    measured_delta = ((measured[:, :, 0] - measured[:, :, 1]) / 2).reshape(HORIZON, -1, 108)
    usable = paired(trace["eligible"] & trace["full"] & trace["unprojected"]).all(2).flatten(1)
    usable = usable.long().cumprod(0).bool()
    noise = paired(trace["probe_repeat_delta"]).amax(2).reshape(HORIZON, -1, 108)
    start = state.reshape(count, 2, CASES_PER_AXIS, 108)[:, 0].reshape(-1, 108)
    aux = servo.reshape(count, 2, CASES_PER_AXIS, 54)[:, 0].reshape(-1, 54)
    axis = indices.reshape(count, 2, CASES_PER_AXIS)[:, 0].reshape(-1)
    sim = task.sim_context[:len(start)]

    def joint_geometry(values):
        q = values[:, :54]
        geom = task.geometry(q)
        return torch.cat((q, geom.tips.flatten(1), geom.cross.flatten(1)), -1)

    def dynamics(issued):
        x, memory = start, aux
        outputs = []
        for u in issued:
            applied = task.physics.profile.applied_interval(memory, u)
            x, _ = wm(x, applied.mean(1), torch.cat((x, memory, sim), -1))
            memory = applied[:, -1]
            outputs.append(joint_geometry(x))
        return torch.stack(outputs)

    _, model_derivative = torch.autograd.functional.jvp(dynamics, center, direction)
    measured_states = measured.reshape(HORIZON, count, 2, CASES_PER_AXIS, 108)
    truth = [(joint_geometry(p[:, 0].reshape(-1, 108)) -
              joint_geometry(p[:, 1].reshape(-1, 108))) / 2 for p in measured_states]
    truth = torch.stack(truth)
    measured_geometry_noise = torch.stack([
        (joint_geometry(row) - joint_geometry(other))[:, 54:].norm(dim=-1)
        for row, other in zip(trace["state"], trace["probe_repeat_state"], strict=True)
    ])
    geometry_noise = paired(measured_geometry_noise).amax(2).flatten(1)
    row = torch.arange(len(axis), device=axis.device)
    score = {}
    geometry_samples = {}
    for h in REPORT_STEPS:
        p, t = model_derivative[h - 1], truth[h - 1]
        p_axis, t_axis = p[row, axis], measured_delta[h - 1, row, axis]
        legal = usable[h - 1] & (direction[0, row, axis].abs() >= 1e-5)
        cutoff = (5 * noise[h - 1, row, axis]).clamp_min(1e-4)
        supported = legal & (t_axis.abs() >= cutoff) & torch.isfinite(p_axis)
        response_truth, response_model = t[:, 54:], p[:, 54:]
        geom_floor = (5 * geometry_noise[h - 1]).clamp_min(5e-5)
        geom_ok = legal & (response_truth.norm(dim=-1) >= geom_floor) & torch.isfinite(response_model).all(-1)
        cosine = torch.nn.functional.cosine_similarity(response_truth, response_model)
        ratios = (response_model - response_truth).norm(dim=-1) / response_truth.norm(dim=-1).clamp_min(1e-9)
        out = []
        geometry_rows = []
        for k in range(count):
            slots = slice(k * CASES_PER_AXIS, (k + 1) * CASES_PER_AXIS)
            active, geometry = supported[slots], geom_ok[slots]
            tp, pp = t_axis[slots][active], p_axis[slots][active]
            geometry_rows.append((cosine[slots][geometry].tolist(), ratios[slots][geometry].tolist()))
            out.append(dict(planned=CASES_PER_AXIS, legally_paired=int(legal[slots].sum()),
                            direction_observed=int(active.sum()), geometry_observed=int(geometry.sum()),
                            sign_match=float((tp.sign() == pp.sign()).float().mean()) if len(tp) else None,
                            geometry_cosine=float(cosine[slots][geometry].median()) if geometry.any() else None,
                            geometry_relative_error=float(ratios[slots][geometry].median()) if geometry.any() else None,
                            measured_repeat_noise_rad=float(noise[h - 1, row, axis][slots].amax()),
                            measured_geometry_repeat_noise_m=float(geometry_noise[h - 1, slots].amax())))
        score[str(h)] = out
        geometry_samples[str(h)] = geometry_rows
    return score, geometry_samples


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("model", "catalog", "library", "output", "checkpoint"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--pulse-ticks", type=int, default=1, choices=(1, 8))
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
    guard = SampledProjection(robot, "cuda:0", NativeSampledGeometry(robot, args.library, args.workers))
    lanes = 2 * CASES_PER_AXIS * AXES_PER_BATCH
    task = FormalResidualTask(robot, WarpServo(robot, lanes, profile), guard, calibration=metadata["calibration"])
    _, _, digest, evidence, wm = next(checkpoints([args.checkpoint], robot, task))
    if evidence["train_catalog"] != sha(args.catalog / "manifest.json") or evidence["train_wm_holdout"] != roots:
        raise ValueError("Checkpoint uses a different scope")
    starts = select_sources(catalog, CASES_PER_AXIS // 2)
    result = {str(h): {} for h in REPORT_STEPS}
    groups = ("left_arm", "right_arm", "left_hand", "right_hand")
    group_axes = [groups[0]] * 7 + [groups[1]] * 7 + [groups[2]] * 20 + [groups[3]] * 20
    raw_group_geometry = {str(h): {g: ([], []) for g in groups} for h in REPORT_STEPS}
    for first in range(0, 54, AXES_PER_BATCH):
        ids, x, s, trace = measured_pairs(task, catalog, starts, first, AXES_PER_BATCH, args.pulse_ticks)
        scores, geometry = compare_gradient(task, wm, x, s, trace, ids, AXES_PER_BATCH)
        for key, rows in scores.items():
            result[key].update({robot.names[i]: row for i, row in enumerate(rows, first)})
            for i, (cosines, errors) in enumerate(geometry[key], first):
                group = raw_group_geometry[key][group_axes[i]]
                group[0].extend(cosines)
                group[1].extend(errors)
        print(f"scored axis batch {first}–{first + AXES_PER_BATCH - 1}", flush=True)
    meets = all(row["direction_observed"] >= 32 and row["sign_match"] >= .9
                for horizon in result.values() for row in horizon.values())
    mechanics = {h: {name: {
        "support": len(pair[0]),
        "geometry_cosine_p50": float(torch.quantile(torch.tensor(pair[0]), .5)) if pair[0] else None,
        "relative_geometry_error_p50": float(torch.quantile(torch.tensor(pair[1]), .5)) if pair[1] else None,
    } for name, pair in by_group.items()} for h, by_group in raw_group_geometry.items()}
    json_file(args.output, {"scope": "C0_WM_ACTION_SENSITIVITY_FIXED_TRAIN_HOLDOUT",
                           "source_roots": roots, "checkpoint_sha256": digest,
                           "command_perturbation_ticks": args.pulse_ticks,
                           "axis_direction_check_pass": meets, "axis_results": result,
                           "mechanical_group_geometry": mechanics,
                           "full_qualification": False})


if __name__ == "__main__":
    main()
