#!/usr/bin/env python3
"""Run matched B0/B54 physics and a bounded 54-axis kinematic improvement probe."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from dexgym.tasks.direct.wholebody_s05.v1.learning.catalog import indexed
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import TICK_NS, file_sha, write_json
from dexgym.tasks.direct.wholebody_s05.v1.task import DT, SUBSTEPS
from dexgym.tasks.direct.wholebody_s05.v1.task.geometry import difference
from dexgym.tasks.direct.wholebody_s05.v1.task.observation import velocity_mask
from dexgym.tasks.direct.wholebody_s05.v1.task.physics import ServoProfile
from dexgym.tasks.direct.wholebody_s05.v1.task.safety import Stop
from dexgym.tasks.direct.wholebody_s05.v1.task.smoke import make_task
from dexgym.tasks.direct.wholebody_s05.v2.reference import pack_target, select
from dexgym.tasks.direct.wholebody_s05.v2.task import DirectResidualTask
from swept_live_guard import SIGNED_SHA, verified_robot


def tasks(robot, calibration):
    factory = partial(DirectResidualTask, calibration=calibration)
    return [make_task(robot, 1, ServoProfile(), mode, "cpu", task_type=factory)[0] for mode in ("B0", "B54")]


@torch.no_grad()
def paired(robot, selection):
    zero = torch.zeros(1, 54)
    baseline, residual = tasks(robot, selection.calibration)
    target = pack_target(selection, residual.geometry, device="cpu", generation=0)
    count = len(target.tick_ns)
    report = {}
    for static in (False, True):
        for task in (baseline, residual):
            task.reset(torch.tensor([0]), target.nominal[:1], zero)
        rows = []
        for i in range(count):
            frame = indexed(target, torch.tensor([0 if static else i]))
            if static:
                frame = frame._replace(tick_ns=target.tick_ns[:1]+i*TICK_NS)
            for task in (baseline, residual):
                task.observe(frame)
            a, b = baseline.step(zero), residual.step(zero)
            matched = all(torch.equal(getattr(a, key), getattr(b, key)) for key in
                          ("c", "u", "ctrl", "x1_pre_reset", "events", "reward", "substeps"))
            if not matched:
                raise RuntimeError("B0 and B54 zero policy differ on paired actual physics")
            rows.append({"legal": bool(a.valid[0]), "substeps": int(a.substeps[0]), "event": int(a.events[0]),
                         "reward": float(a.reward[0])})
            if bool(a.terminated[0]):
                break
        report["static" if static else "dynamic"] = rows
    residual.reset(torch.tensor([0]), target.nominal[:1], zero)
    first = indexed(target, torch.tensor([0]))
    residual.observe(first)
    action = zero.clone()
    action[0, 14] = float("nan")
    fault = residual.step(action)
    if not (int(fault.events[0]) & Stop.INVALID_ACTION) or float(fault.reward[0]) != 0.0:
        raise RuntimeError("Nonfinite command did not follow the independent guard")
    return target, residual, report, {"event": int(fault.events[0]), "substeps": int(fault.substeps[0]),
                                      "fallback": bool(fault.fallback[0]), "reward": float(fault.reward[0])}


@torch.no_grad()
def capacity(target, task):
    """Three greedy rounds at fixed named frames, with independently proved endpoints."""
    scale = task.guard.scale
    axes = torch.eye(54)
    report = []
    for i in (0, 3, 6, 9):
        frame = indexed(target, torch.tensor([i]))
        nominal = frame.nominal[0]

        def score(q):
            g = task.geometry(q)
            goal = indexed(frame, torch.zeros(len(q), dtype=torch.long))
            available = torch.ones(len(q), dtype=torch.bool)
            zeros = torch.zeros_like(q)
            scalar = zeros[:, 0]
            return task.reward(g, difference(g, g, DT), g.geometry_mask, velocity_mask(available), goal,
                               zeros, zeros, zeros, scale, ~available, ~available, scalar,
                               scalar + task.reward.clearance + task.reward.margin_band, available).value

        q0 = np.asarray(nominal)
        legal = task.guard.positions_valid(nominal[None])[0] and task.guard.sweep.permits(q0, q0)
        row = {"tick_ns": int(frame.tick_ns[0]), "baseline_static_legal": bool(legal)}
        if not legal:
            report.append(row)
            continue
        base = float(score(nominal[None])[0])
        row["B0"] = {"reward": base, "accepted_updates": 0}
        for label, indices in (("B14", slice(0, 14)), ("B40", slice(14, 54)), ("B54", slice(0, 54))):
            current = nominal.clone()
            value, updates, rejected = base, 0, 0
            for strength in (.5, .25, .125):
                change = axes[indices] * scale * strength
                proposed = current + torch.cat((-change, change))
                low = torch.maximum(nominal-scale, task.guard.bounds[:, 0])
                high = torch.minimum(nominal+scale, task.guard.bounds[:, 1])
                proposed = proposed.clamp(low, high)
                scores = score(proposed)
                scores[~task.guard.positions_valid(proposed)] = -torch.inf
                for j in torch.argsort(scores, descending=True):
                    if float(scores[j]) <= value + 1e-8:
                        break
                    if not task.guard.sweep.permits(q0, proposed[j].numpy()):
                        rejected += 1
                        continue
                    current, value = proposed[j], float(scores[j])
                    updates += 1
                    break
            row[label] = {"reward": value, "improvement": value-base, "accepted_updates": updates,
                          "unproven_search_candidates": rejected, "max_residual_deg": float(
                              torch.rad2deg((current-nominal).abs().amax()))}
        report.append(row)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "physical", "model", "model-receipt", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    import json
    torch.set_num_threads(1)
    robot = verified_robot(args.model, SIGNED_SHA, json.loads(args.model_receipt.read_bytes())["model_identity"]["signed"])
    selection = select(args.candidate, args.physical)
    target, residual, pairs, fault = paired(robot, selection)
    write_json(args.out, {
        "scope": "DIAGNOSTIC_ONLY", "inputs": selection.evidence, "model_receipt_sha256": file_sha(args.model_receipt),
        "command_modes": "B0 and 54-axis zero action strict execution equivalence",
        "paired_rollouts": pairs, "all_pair_ticks_complete": all(
            len(r) == len(target.tick_ns) and all(x["legal"] and x["substeps"] == SUBSTEPS for x in r) for r in pairs.values()),
        "invalid_action_control": fault, "kinematic_capacity": capacity(target, residual),
        "capacity_qualification": "bounded greedy static reward witness; continuous straight-line clearance only",
    })


if __name__ == "__main__":
    main()
