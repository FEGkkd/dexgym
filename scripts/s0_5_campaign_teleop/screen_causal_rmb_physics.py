#!/usr/bin/env python3
"""Sampled signed-model CPU execution for an offline candidate reference bank."""

import argparse
from collections import Counter
from enum import IntEnum
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import mujoco

from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import TICK_NS, file_sha, write_json, write_partition
from dexgym.tasks.direct.wholebody_s05.v1.task import PHYSICS_DT, SUBSTEPS
from dexgym.tasks.direct.wholebody_s05.v1.task.native_sweep import NativeSweep
from dexgym.tasks.direct.wholebody_s05.v1.task.physics import CpuServo, ServoProfile, signature
from dexgym.tasks.direct.wholebody_s05.v1.task.safety import SafetyProjection, Stop
from swept_live_guard import SIGNED_SHA, verified_robot


SCHEMA = "s05.sampled_physics_rmb_candidate.v1"
MAX_STEP_RAD = np.asarray([.027] * 14 + [.10] * 40)
FIELDS = ("tick_ns", "joint_valid", "generation", "segment", "q_nominal", "nominal_valid", "start_active")
STATE_FIELDS = ("q", "qd", "servo_target", "ctrl", "torque")


class Reason(IntEnum):
    COMPLETE = 0
    INPUT_INVALID = 1
    START_UNAVAILABLE = 2
    NOMINAL_UNAVAILABLE = 3
    NOMINAL_LIMIT = 4
    NOMINAL_CLEARANCE = 5
    COMMAND_RATE = 6
    ACTUAL_CLEARANCE = 7
    ACTUAL_CONTACT = 8
    ACTUAL_LIMIT = 9
    ACTUAL_SPEED = 10
    TORQUE_LIMIT = 11
    FEEDBACK_INVALID = 12
    TIMING_ERROR = 13
    HAND_PROJECTION_UNRESOLVED = 14
    NOMINAL_CONTACT = 15


class SampledCandidateServo(CpuServo):
    """Isolated physical screening at the configured 500 Hz.

    The task's standard CpuServo retains its continuous path proof. This
    derivative records discrete contact and clearance on the integrated state.
    """

    def __init__(self, robot, num_envs, profile, *, sampled_clearance_m=None):
        super().__init__(robot, num_envs, profile)
        self.sampled_clearance_m = robot.clearance_m if sampled_clearance_m is None else sampled_clearance_m

    def _path_valid(self, guard, before, actual, gap):
        return self._gap_valid(gap)

    def _gap_valid(self, gap):
        return np.isfinite(gap) and gap >= self.sampled_clearance_m


class DiagnosticGapSweep(NativeSweep):
    def minimum_gap(self, data, cap=.005):
        broad = np.linalg.norm(data.geom_xpos[self.a] - data.geom_xpos[self.b], axis=1) - self.radii
        if not np.isfinite(broad).all():
            return np.nan
        gap = cap
        for k in np.flatnonzero((broad <= cap) | self.has_plane):
            value = mujoco.mj_geomDistance(self.model, data, int(self.a[k]), int(self.b[k]), float(cap), None)
            if not np.isfinite(value):
                return np.nan
            gap = min(gap, value)
        return gap


def read_arrays(directory, entry, fields):
    relative = Path(entry["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Partition path escapes the candidate directory")
    arrays = {}
    for key in fields:
        path = directory / relative / f"{key}.npy"
        descriptor = entry["arrays"][key]
        if file_sha(path) != descriptor["sha256"]:
            raise ValueError(f"Candidate array hash differs: {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(array.shape) != descriptor["shape"] or array.dtype.str != descriptor["dtype"]:
            raise ValueError(f"Candidate array layout differs: {path}")
        if len(array) != entry["rows"]:
            raise ValueError(f"Candidate array denominator differs: {path}")
        arrays[key] = array
    return arrays


def output_arrays(ticks):
    rows = len(ticks)
    values = {f"{field}_substep": np.zeros((rows, SUBSTEPS, 54), dtype="<f4") for field in STATE_FIELDS}
    values.update({field: np.zeros((rows, 54), dtype="<f4") for field in (
        "q_start", "qd_start", "q_actual", "qd_actual", "q_issued", "q_servo_target")})
    values.update({
        "tick_ns": np.asarray(ticks, dtype="<i8"),
        "actual_timestamp_ns": np.zeros(rows, dtype="<i8"),
        "contact_substep": np.zeros((rows, SUBSTEPS, 13), dtype=bool),
        "penetration_substep_m": np.zeros((rows, SUBSTEPS), dtype="<f4"),
        "clearance_substep_m": np.zeros((rows, SUBSTEPS), dtype="<f4"),
        "substep_observed": np.zeros((rows, SUBSTEPS), dtype=bool),
        "coupling_margin_substep_rad": np.zeros((rows, SUBSTEPS), dtype="<f4"),
        "joint_margin_substep_rad": np.zeros((rows, SUBSTEPS), dtype="<f4"),
        "substep_event": np.zeros((rows, SUBSTEPS), dtype="<u2"),
        "reason": np.zeros(rows, dtype=np.uint8),
        "reset_boundary": np.zeros(rows, dtype=bool),
        "physical_valid": np.zeros(rows, dtype=bool),
        "history_valid": np.zeros(rows, dtype=bool),
        "physical_segment": np.zeros(rows, dtype="<i4"),
        "physical_substeps": np.zeros(rows, dtype=np.uint8),
        "actual_wrist_xyz": np.zeros((rows, 2, 3), dtype="<f4"),
        "actual_wrist_rotation": np.zeros((rows, 2, 3, 3), dtype="<f4"),
        "actual_palm_xyz": np.zeros((rows, 2, 3), dtype="<f4"),
        "actual_palm_rotation": np.zeros((rows, 2, 3, 3), dtype="<f4"),
        "actual_local_landmarks_xyz": np.zeros((rows, 2, 5, 4, 3), dtype="<f4"),
        "actual_world_landmarks_xyz": np.zeros((rows, 2, 5, 4, 3), dtype="<f4"),
    })
    return values


class Screen:
    servo_class = SampledCandidateServo

    def __init__(self, robot, *, sampled_clearance_m=None):
        self.robot = robot
        self.profile = ServoProfile()
        self.servo = self.servo_class(robot, 1, self.profile, sampled_clearance_m=sampled_clearance_m)
        self.sampled_clearance_m = self.servo.sampled_clearance_m
        if not np.isfinite(self.sampled_clearance_m) or self.sampled_clearance_m < 0:
            raise ValueError("Sampled MuJoCo clearance must be finite and nonnegative")
        sweep = DiagnosticGapSweep(robot) if sampled_clearance_m is not None else None
        self.guard = SafetyProjection(robot, device="cpu", max_step=MAX_STEP_RAD, sweep=sweep)
        self.last_tick = self.last_segment = self.last_q = None
        self.segment = self.length = 0
        self.observed_minimum_gap = .005
        self.reason_counts = Counter()
        self.counts = Counter()
        self.speed_limit = MAX_STEP_RAD / (TICK_NS * 1e-9)

    def boundary(self):
        self.last_q = None
        self.length = 0

    def run_row(self, source, i, values):
        q = np.array(source["q_nominal"][i], dtype=np.float64)
        tick = int(source["tick_ns"][i])
        segment = int(source["generation"][i]), int(source["segment"][i])
        prior_tick = self.last_tick
        if prior_tick is not None and tick <= prior_tick:
            raise ValueError("Root timestamp order reversed")
        if prior_tick is None or tick - prior_tick != TICK_NS or segment != self.last_segment:
            self.boundary()
        self.last_tick, self.last_segment = tick, segment
        if not source["joint_valid"][i]:
            return Reason.INPUT_INVALID
        if not source["start_active"][i]:
            return Reason.START_UNAVAILABLE
        if not source["nominal_valid"][i]:
            if "source_nominal_valid" in source and source["source_nominal_valid"][i]:
                return Reason.HAND_PROJECTION_UNRESOLVED
            return Reason.NOMINAL_UNAVAILABLE
        command = torch.from_numpy(q[None])
        if not self.guard.positions_valid(command)[0]:
            return Reason.NOMINAL_LIMIT
        gap = self.guard.sweep.pose_gap(q)
        if not np.isfinite(gap) or gap < self.sampled_clearance_m:
            return Reason.NOMINAL_CLEARANCE
        if self.sampled_clearance_m == 0:
            self.robot.set(q, contacts=True)
            if any(contact.dist < -1e-9 for contact in self.robot.data.contact):
                return Reason.NOMINAL_CONTACT
        if self.last_q is not None and np.any(np.abs(q - self.last_q) > MAX_STEP_RAD + 1e-9):
            return Reason.COMMAND_RATE
        if self.last_q is None:
            self.servo.reset(torch.tensor([0]), command, torch.zeros_like(command))
            self.segment += 1
            values["reset_boundary"][i] = True
        before = self.servo.state()[0].numpy()
        values["q_start"][i], values["qd_start"][i] = before[:54], before[54:]
        values["q_issued"][i] = q
        result = Reason.COMPLETE

        def observe(env, j, pos, vel, applied, ctrl, torque, contacts, depth, clearance, event):
            nonlocal result
            for field, data in zip(STATE_FIELDS, (pos, vel, applied, ctrl, torque), strict=True):
                values[f"{field}_substep"][i, j] = data
            values["substep_observed"][i, j] = True
            values["contact_substep"][i, j] = contacts
            values["penetration_substep_m"][i, j] = depth
            values["clearance_substep_m"][i, j] = clearance if np.isfinite(clearance) else 0.
            values["substep_event"][i, j] = event
            low, high = self.robot.bounds.T
            margin = np.minimum(pos-low, high-pos)
            coupling = self.guard.coupling_limit - self.robot.coupling @ pos
            values["joint_margin_substep_rad"][i, j] = margin.min()
            values["coupling_margin_substep_rad"][i, j] = coupling.min()
            self.observed_minimum_gap = min(self.observed_minimum_gap, clearance)
            self.counts["contact_substeps"] += bool(contacts.any())
            self.counts["penetration_substeps"] += depth > 0
            if event & Stop.TIMING:
                result = Reason.TIMING_ERROR
            elif not self.servo._contact_valid(self.servo.data[env], depth):
                result = Reason.ACTUAL_CONTACT
            elif not np.isfinite(clearance):
                result = Reason.FEEDBACK_INVALID
            elif not self.servo._gap_valid(clearance):
                result = Reason.ACTUAL_CLEARANCE
            elif min(margin.min(), coupling.min()) < -2e-6:
                result = Reason.ACTUAL_LIMIT
            elif np.any(np.abs(vel) > self.speed_limit + 2e-5):
                result = Reason.ACTUAL_SPEED
            elif np.any(np.abs(torque) > self.servo.effort + 1e-4):
                result = Reason.TORQUE_LIMIT
            elif event:
                result = Reason.FEEDBACK_INVALID

        out = self.servo.interval(command, torch.tensor([True]), self.guard, observe_substep=observe)
        steps = int(out.substeps[0])
        values["physical_substeps"][i] = steps
        values["actual_timestamp_ns"][i] = tick + round(steps * PHYSICS_DT * 1e9)
        self.counts["physics_substeps"] += steps
        self.counts["rows_attempted"] += 1
        observed = int(np.count_nonzero(values["substep_observed"][i]))
        if not observed or observed != steps or int(out.event[0]) & Stop.BAD_FEEDBACK:
            return Reason.FEEDBACK_INVALID
        state = out.state[0].numpy()
        values["q_actual"][i], values["qd_actual"][i] = state[:54], state[54:]
        values["q_servo_target"][i] = out.servo[0].numpy()
        g = self.robot.geometry(state[:54])
        for name, data in zip(("wrist_xyz", "wrist_rotation", "palm_xyz", "palm_rotation",
                                "local_landmarks_xyz", "world_landmarks_xyz"),
                               (g.wrists, g.rotations, g.palm, g.palm_rotation, g.local, g.landmarks), strict=True):
            values[f"actual_{name}"][i] = data
        if steps != SUBSTEPS:
            return result if result != Reason.COMPLETE else Reason.TIMING_ERROR
        if result != Reason.COMPLETE:
            return result
        self.last_q = q
        self.length += 1
        values["physical_valid"][i] = True
        values["physical_segment"][i] = self.segment
        values["history_valid"][i] = self.length >= 5
        self.counts["completed_rows"] += 1
        self.counts["history_rows"] += self.length >= 5
        self.counts["qualified_segments"] += self.length == 1
        return Reason.COMPLETE

    def partition(self, source):
        values = output_arrays(source["tick_ns"])
        for i in range(len(source["tick_ns"])):
            reason = self.run_row(source, i, values)
            self.reason_counts[reason.name] += 1
            values["reason"][i] = reason
            if reason != Reason.COMPLETE:
                self.boundary()
        return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "model", "model-receipt", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    started = perf_counter()
    torch.set_num_threads(1)
    source = json.loads(args.candidate.read_bytes())
    model_identity = json.loads(args.model_receipt.read_bytes())["model_identity"]["signed"]
    robot = verified_robot(args.model, SIGNED_SHA, model_identity)
    if source["signed_model_sha256"] != SIGNED_SHA:
        raise ValueError("Candidate FK and execution do not identify the same signed model")
    simulator = Screen(robot)
    args.out.mkdir(parents=True, exist_ok=False)
    partitions = []
    for entry in source["partitions"]:
        inputs = read_arrays(args.candidate.parent, entry, FIELDS)
        values = simulator.partition(inputs)
        index = write_partition(args.out / entry["path"], values)
        partitions.append({k: entry[k] for k in ("key", "path", "rows", "source_manifest_sha256")} | {"arrays": index})
    planned = sum(x["rows"] for x in partitions)
    if planned != source["planned_ticks"] or planned != sum(simulator.reason_counts.values()):
        raise ValueError("Candidate or screened output lost original denominator")
    stats = dict(simulator.counts)
    write_json(args.out / "manifest.json", {
        "schema": SCHEMA, "scope": "SAMPLED_SIMULATION_CANDIDATE", "root": source["root"], "split": source["split"],
        "formal_coverage_credit": False, "continuous_path_proof": False, "hardware_authority": False,
        "candidate_manifest_sha256": file_sha(args.candidate),
        "signed_model_sha256": SIGNED_SHA, "servo_signature": signature(robot, simulator.profile),
        "source_denominators": source["denominators"], "planned_ticks": planned, "partitions": partitions,
        "reason_ids": {item.name: item.value for item in Reason}, "reason_counts": dict(simulator.reason_counts),
        "physical_counts": stats, "minimum_observed_clearance_m_capped_at_5mm": simulator.observed_minimum_gap,
        "command_max_step_rad": MAX_STEP_RAD.tolist(), "sampled_clearance_min_m": robot.clearance_m,
        "actual_timing": "q_actual sampled after issued interval; q_start is the causal interval-start state",
        "reset_semantics": "same-source subsequent eligible q_nominal with zero initial velocity and matched Servo",
        "wall_s": perf_counter() - started,
    })
    print(source["root"], planned, stats, dict(simulator.reason_counts), flush=True)


if __name__ == "__main__":
    main()
