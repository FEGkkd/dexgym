#!/usr/bin/env python3
"""Build the signed Root05 native-event/Marvin/MuJoCo diagnostic candidate."""

import argparse
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from build_offline_rmb_diagnostic import DOCS, generation, implementation, valid_input
from dexgym.tasks.direct.wholebody_s05.v1.rmb.home_anchored_intent import (
    SignedHumanPartition, SimulationIntent, lock_registered_start,
)
from dexgym.tasks.direct.wholebody_s05.v1.rmb.offline_nominal import (
    OfflineNominalStatus, OfflineTeleopNominal,
)
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import TICK_NS, file_sha, write_json
from dexgym.tasks.direct.wholebody_s05.v1.rmb.teleop_native import TeleopNative
from dexgym.tasks.direct.wholebody_s05.v1.task.physics import ServoProfile, signature
from dexgym.tasks.direct.wholebody_s05.v1.task.safety import Stop
from functional_hand_intent_candidate import HandIntent
from group_admission import GROUPS, HOLD_MAX_DEPTH, RECOVERY_SUBCYCLES, GroupedLockstep, admit_groups
from home_anchored_start_anchor import hmb_five_rows, train_reader
from link_native_raw_event_partitions import EVENTS_NAME
from native_event_replay import (
    ARCHIVE_SHA256, GRID_TOLERANCE_NS, RECEIPT_NAME, ROOT, SAMPLE_NAME, SIDES, UPDATE_NAME, ZOH_NAME, ZOH_NS,
    compressed_rows, write_row,
)
from native_hand_driver_probe import build_driver, controls
from offline_rmb_lockstep import ACTIVE, PROOF
from replay_dcr009_guarded_diagnostic import ROOT_FIVE_PLAN_SHA, SIGNED_SHA, check_scope
from replay_home_anchored_pilot import palm_poses, read_frames
from swept_live_guard import EXACT_MODEL_RECEIPT_SHA, Reason, verified_robot


SUBSTEPS = TICK_NS // ZOH_NS
ARM_STRIDE = 2
START_VALID_NS = 100_000_000
SCOPE = "DIAGNOSTIC_ONLY"
INPUT_SHA = {
    UPDATE_NAME: ARCHIVE_SHA256["archived_a"],
    ZOH_NAME: "1343b71c84ff34dbae8e5d02f6c15d5d0ab215591e024e9d80ee854e9ac3fa56",
    SAMPLE_NAME: "54a79cf8d52601fc8c03045db60d584c2d3b0dbfe3fd84eab255e5fb207b903e",
    EVENTS_NAME: "80c02192e9c11e4c62b1eeb7b0852e89a0bf3bcd00a15dc5c7ceb69a280e07cf",
}
MARVIN_BRIDGE_SHA = "510b1f10620ac69aa277d85e3399921a9050521aee10b934b62502dbd09ee5d4"
MARVIN_CONFIG_SHA = "ce20b1a80974c3ed58cdac4973152625096c8ad93a779e5fd4108c26ce19bd52"


def load_native(replay, annotated_path, joint_names):
    """Bind each original writer event to its archived native Session output."""
    path = replay / RECEIPT_NAME
    receipt = json.loads(path.read_bytes())
    if (receipt["root"] != ROOT or receipt["historical_teleop_callback_clock"] != "UNOBSERVED"
            or receipt["session_creations_per_side"] != 1 or receipt["partition_resets"] != 0
            or receipt["explicit_session_resets"] != 0 or not receipt["callback_output_byte_identical_to_a"]
            or [name for side in SIDES for name in receipt["joint_names"][side]] != list(joint_names)):
        raise ValueError("Native replay qualification or joint order differs")
    paths = {name: replay / name for name in (UPDATE_NAME, ZOH_NAME, SAMPLE_NAME)}
    paths[EVENTS_NAME] = annotated_path
    hashes = {name: file_sha(file) for name, file in paths.items()}
    if hashes != INPUT_SHA or any(receipt["output_sha256"][name] != hashes[name]
                                  for name in (UPDATE_NAME, ZOH_NAME, SAMPLE_NAME)):
        raise ValueError("Signed native source and replay hashes differ")
    return receipt, hashes | {RECEIPT_NAME: file_sha(path)}


class RecordedHands:
    """Track the complete event stream, dispatching publications when their writer times are available."""

    def __init__(self, native, original):
        self.events = zip(map(json.loads, native), map(json.loads, original), strict=True)
        self.pending = next(self.events, None)
        self.latest = [None, None]
        self.driver_accepted = [None, None]
        self.sequences = [0, 0]
        self.previous = None
        self.count = Counter()

    def consume(self, cutoff, driver=None):
        if self.previous is not None and cutoff < self.previous:
            raise ValueError("Root05 native replay cutoff reversed")
        self.previous = cutoff
        dispatched = []
        while self.pending is not None and self.pending[0]["receive_ns"] <= cutoff:
            native, raw = self.pending
            event = raw["event"]
            side = SIDES.index(native["side"])
            stamp = native["receive_ns"]
            if any(native[key] != event[key] for key in ("side", "receive_ns", "source_index")):
                raise ValueError("Original writer event and native output order differ")
            self.count[native["side"]] += 1
            self.pending = next(self.events, None)
            if not native["published"]:
                continue
            identity = {key: event[key] for key in ("source_index", "source_instance", "writer_sequence",
                                                   "receive_ns", "collector_mono_ns", "sdk_source_stamp_raw",
                                                   "manus_header_ns", "asset_sha256", "topology_id")}
            identity["storage_partition"] = raw["storage_partition"]
            identity["validity"] = raw["validity"]
            self.latest[side] = {**identity, "q_wuji_raw": native["raw_rad"],
                                 "q_wuji_filtered": native["filtered_rad"]}
            if driver is not None:
                self.sequences[side] += 1
                accepted = driver.receive(side, stamp, stamp, self.sequences[side], native["filtered_rad"])
                dispatched.append({**identity, "side": native["side"], "driver_accepted": accepted})
                if accepted:
                    self.driver_accepted[side] = identity
        return dispatched


class NativeArmsAndStart(OfflineTeleopNominal):
    """Existing native Marvin chain, with a frozen native Wuji posture for staged START."""

    def __init__(self, robot, kernel, frames):
        super().__init__(robot, kernel, SimpleNamespace(reset=lambda: None), frames)

    def refresh(self, target, common, order, source_index, *, tick_ns):
        self.raw_hand, self.filtered_hand = (np.asarray(values, dtype=np.float64) for values in (common, order))
        self.hand_valid = np.asarray(source_index, dtype=bool)


@dataclass(frozen=True)
class PhysicalStep:
    evidence: dict
    observed: dict | None


class NativeLockstep(GroupedLockstep):
    """Retain DCR010's signed starting stage and grouped continuous proof at 2 ms."""

    def __init__(self, robot, nominal, *, hold_depth=HOLD_MAX_DEPTH):
        super().__init__(robot, nominal, hold_escalation=True, hold_depth=hold_depth)
        self.arm = None
        self.recovery_count = np.full(4, RECOVERY_SUBCYCLES * ARM_STRIDE, dtype=np.int16)
        self.recovered = np.ones(4, dtype=bool)
        self.arm_branch_advanced = np.zeros(2, dtype=bool)

    def physical(self, cutoff, target, driver, publications, events, *, arm_boundary, safety_permission):
        base = {"control_ns": cutoff, "wuji": publications, "native_driver_events": events}
        if self.fault:
            return PhysicalStep({**base, "status": "NOT_EXECUTED", "reason": self.fault}, None)
        measured, velocity = self.state()
        snapshot = np.stack((self.issued, self.physics.filtered[0], measured))
        if not np.isfinite(snapshot).all() or not np.isfinite(velocity).all():
            self.fault = "FEEDBACK_INVALID"
            return PhysicalStep({**base, "status": "FAILED", "reason": self.fault}, None)
        if arm_boundary:
            self.arm = self.nominal.propose(target, measured, self.issued, self.branch,
                                            hand_axes=np.zeros(40, dtype=bool))
            self.arm_branch_advanced.fill(False)
        arm = self.arm
        driver_q, watchdog = driver.snapshot(cutoff, measured)
        requested = arm.q_requested.copy()
        requested[14:] = driver_q[14:]
        # Certify the exact float32 vector delivered to the signed servo.
        requested = requested.astype(np.float32).astype(np.float64)
        arm_codes = [OfflineNominalStatus(code).name for code in arm.status[:2]]
        raw_arms = [row.joint_candidate.tolist() if row.ik_target_accepted and np.isfinite(row.joint_candidate).all()
                    else None for row in arm.native_arms]
        base.update(q_marvin_raw=raw_arms or [None, None], marvin_status=arm_codes,
                    marvin_updated=arm_boundary, marvin_tcp_target=serial(arm.native_tcp_target),
                    marvin_branch_before=self.branch.tolist(),
                    q_nominal=requested.tolist(), q_native_driver_hand=driver_q[14:].tolist(),
                    driver_watchdog=watchdog.tolist(), pre_issue_snapshot=snapshot.tolist())
        if arm_boundary:
            base["marvin_kernel"] = [dict(ik_target_accepted=row.ik_target_accepted,
                                          rate_limited=row.rate_limited, workspace_projected=row.workspace_projected,
                                          analytic_braking=row.analytic_braking, safety_code=row.safety_code,
                                          safety_reason=row.safety_reason) for row in arm.native_arms]
        if arm.hard_fault:
            self.fault = "NATIVE_PAIR_HARD_FAULT"
            return PhysicalStep({**base, "status": "FAILED", "reason": self.fault}, None)
        fallback = arm.status[:2] == OfflineNominalStatus.NATIVE_ARM_FALLBACK
        # Watchdog latches a measured hold target in C++; it still goes through the signed proof.
        arm_eligible = np.isin(arm.status[:2], ACTIVE) | fallback
        hand_eligible = np.asarray([safety_permission and hand is not None for hand in publications], dtype=bool)
        eligible = np.r_[arm_eligible, hand_eligible]
        recovery_steps = RECOVERY_SUBCYCLES * ARM_STRIDE
        previous = self.issued.copy()
        admission = admit_groups(previous, requested, self.indices, eligible,
                                 self.recovery_count < recovery_steps,
                                 lambda value: self._checked_proof(value, measured),
                                 prove_hold=lambda value: self._checked_hold(value, measured))
        proof, metrics = admission.final
        checked_hold = admission.hold
        if checked_hold is None and np.array_equal(admission.issued, previous):
            checked_hold = admission.final
        hold_proof, hold_metrics = checked_hold or (None, None)
        failed_trials = [trial["proof"] for group in admission.outcomes for trial in group["trials"]
                         if trial["proof"] != Reason.PERMIT.name]
        base.update(proof=proof.name, proof_metrics=metrics,
                    hold_proof=hold_proof.name if hold_proof is not None else None, hold_metrics=hold_metrics,
                    failed_trial_proofs=failed_trials, groups=admission.outcomes)
        if admission.issued is None:
            self.fault = f"HOLD_INFEASIBLE:{hold_proof.name}"
            return PhysicalStep({**base, "status": "UNKNOWN", "reason": self.fault}, None)
        self.issued = admission.issued.copy()
        exact = np.array([proof == Reason.PERMIT and group["choice"] == "EXACT"
                          for group in admission.outcomes])
        branch_commit = exact[:2] & ~self.arm_branch_advanced
        self.branch[branch_commit] = arm.q_branch[branch_commit]
        self.arm_branch_advanced |= branch_commit
        active = exact & np.r_[arm_eligible & ~fallback, hand_eligible & ~watchdog]
        rejoining = active & ~self.recovered
        self.recovery_count = np.where(active, np.minimum(self.recovery_count + 1, recovery_steps), 0)
        self.recovered = self.recovery_count >= recovery_steps
        base.update(marvin_branch_after=self.branch.tolist(), q_issued=self.issued.tolist(),
                    command_advanced=bool(np.any(self.issued != previous)), active_groups=active.tolist(),
                    rejoining_groups=rejoining.tolist())
        interval = self.physics.interval(torch.as_tensor(self.issued[None], dtype=torch.float32),
                                         torch.ones(1, dtype=torch.bool), self.safety, count=1)
        code = int(interval.event[0])
        sample = self.feedback(interval, cutoff)
        if code & Stop.BAD_FEEDBACK:
            self.fault = "FEEDBACK_INVALID"
        elif code or sample is None:
            self.fault = f"PHYSICS_FAULT:{code}"
        if self.fault:
            status, reason = "FAILED", self.fault
        elif proof in (Reason.SWEEP_UNPROVEN, Reason.TIME_BUDGET) or any(
                explanation in ("SWEEP_UNPROVEN", "TIME_BUDGET") for explanation in failed_trials):
            status, reason = "UNKNOWN", "CONTINUOUS_PROOF_UNRESOLVED"
        elif fallback.any():
            status, reason = "FALLBACK", "NATIVE_MARVIN_FALLBACK"
        elif target is None or watchdog.any():
            status, reason = "HOLD", "SIGNED_INPUT_MISSING" if target is None else "HAND_WATCHDOG"
        elif failed_trials:
            status, reason = "HOLD", "COMMAND_CONSTRAINT"
        elif active.all():
            status, reason = ("RECOVERING", "REJOIN_DWELL") if rejoining.any() else ("ACTIVE", None)
        elif active.any():
            status, reason = "PARTIAL", "INDEPENDENT_GROUP_ADMISSION"
        else:
            status, reason = "HOLD", "NO_ACTIVE_GROUP"
        return PhysicalStep({**base, "status": status, "reason": reason,
                             "physical_event": code, "physical_steps": int(interval.substeps[0]),
                             "observation": sample}, sample if not self.fault else None)

    def feedback(self, interval, cutoff):
        if int(interval.substeps[0]) != 1:
            return None
        q, qd = self.state()
        torque = interval.torque[0, 0].numpy()
        if not (np.isfinite(q).all() and np.isfinite(qd).all() and np.isfinite(torque).all()):
            return None
        contacts = [{"geometry_a": self.physics.model.geom(int(c.geom[0])).name,
                     "geometry_b": self.physics.model.geom(int(c.geom[1])).name, "gap_m": float(c.dist)}
                    for c in self.physics.data[0].contact if c.dist <= 0]
        return {"available_ns": cutoff + ZOH_NS, "q_issued": self.issued.tolist(),
                "q_applied": interval.applied[0, 0].tolist(), "q_measured": q.tolist(),
                "qd_measured": qd.tolist(), "tau_measured": torque.tolist(),
                "actuator_ctrl": interval.ctrl[0, 0].tolist(),
                "minimum_gap_m": float(interval.minimum_gap[0]), "penetration_m": float(interval.depth[0]),
                "contact": interval.contact[0].numpy().astype(bool).tolist(), "contact_pairs": contacts}


def serial(value):
    return None if value is None else value.tolist()


def at_signed(samples, tick, timestamp):
    return next((sample for sample in reversed(samples) if 0 <= tick - sample[timestamp] < ZOH_NS), None)


def geometry_record(geometry):
    return {"wrist_world_m": geometry.wrists.tolist(), "wrist_world_rotation": geometry.rotations.tolist(),
            "fingertip_world_m": geometry.tips.tolist(), "landmark_palm_m": geometry.local.tolist(),
            "landmark_world_m": geometry.landmarks.tolist()}


def geometry_error(robot, sample, mapped, intents):
    if sample is None:
        return None, None
    actual = robot.geometry(sample["q_measured"])
    record = geometry_record(actual)
    error = {"hand_functional": {side: intent.errors(actual.local[i]) for i, (side, intent) in
                                 enumerate(zip(SIDES, intents, strict=True)) if intent is not None},
             "issued_to_measured_rad": np.abs(np.asarray(sample["q_issued"]) - sample["q_measured"]).tolist()}
    target = mapped["robot_morphology_target"]
    scoring = mapped["simulation_scoring_tcp"]
    if scoring is None:
        return record, error
    angle = Rotation.from_matrix(scoring[:, :3, :3].transpose(0, 2, 1) @ actual.rotations).magnitude()
    target_wrist = scoring[:, :3, 3]
    actual_relative = actual.rotations[0].T @ actual.rotations[1]
    target_relative = scoring[0, :3, :3].T @ scoring[1, :3, :3]
    error.update(wrist_position_m=np.linalg.norm(actual.wrists - target_wrist, axis=-1).tolist(),
                 wrist_rotation_rad=angle.tolist(),
                 wrist_midpoint_m=float(np.linalg.norm(actual.wrists.mean(0) - target_wrist.mean(0))),
                 wrist_separation_m=float(abs(np.linalg.norm(actual.wrists[1] - actual.wrists[0])
                                             - np.linalg.norm(target_wrist[1] - target_wrist[0]))),
                 relative_wrist_translation_m=float(np.linalg.norm(
                     actual.rotations[0].T @ (actual.wrists[1] - actual.wrists[0])
                     - scoring[0, :3, :3].T @ (target_wrist[1] - target_wrist[0]))),
                 relative_wrist_rotation_rad=float(Rotation.from_matrix(target_relative.T @ actual_relative).magnitude()))
    if target is not None:
        error["legacy_morphology_tip_m"] = np.linalg.norm(actual.tips - target["world_tip_xyz"], axis=-1).tolist()
    return record, error


def hand_intents(human, bases):
    values = []
    for raw, basis in zip(human.manus_local, bases, strict=True):
        try:
            values.append(None if raw is None else HandIntent.from_raw(raw, basis))
        except ValueError:
            values.append(None)
    return values


def stage_start(executor, start_wrist, mapped, hands, start_ns, stream):
    latest = hands.latest
    valid = [item is not None and 0 <= start_ns - item["receive_ns"] <= START_VALID_NS for item in latest]
    if not all(valid):
        return {"status": "START_UNQUALIFIED", "reason": "NO_FRESH_NATIVE_WUJI_START", "stages": []}

    def observe(stage, tick, result, state):
        q, qd = state
        write_row(stream, {"stage": stage, "stage_tick": tick, "proof": result.proof,
                           "proof_metrics": result.request_metrics, "hold_proof": result.hold_proof,
                           "fault": result.fault, "sim_time_s": float(executor.physics.data[0].time),
                           "q_nominal": result.proposal.q_requested.tolist(), "q_issued": serial(result.issued),
                           "q_measured": q.tolist() if np.isfinite(q).all() else None,
                           "qd_measured": qd.tolist() if np.isfinite(qd).all() else None})

    return executor.preposition(start_wrist, mapped["simulation_scoring_tcp"],
                                [item["q_wuji_raw"] for item in latest],
                                [item["q_wuji_filtered"] for item in latest], valid, observe=observe)


def partner(input_row, partition, index, tick):
    if (input_row["partition"], input_row["partition_tick"], input_row["tick_ns"]) != (partition, index, tick):
        raise ValueError("Native 50 Hz sample and original signed HMB row differ")
    if not 0 <= tick - input_row["zoh_cutoff_ns"] < ZOH_NS:
        raise ValueError("Native signed sample uses the wrong 500 Hz cutoff")
    return input_row["hands"]


def update_metrics(metrics, error, observation):
    if observation is None:
        return
    metrics["actual_clearance_m"].append(observation["minimum_gap_m"])
    metrics["measured_peak_speed_rad_s"].append(np.max(np.abs(observation["qd_measured"])))
    for name, value in error.items():
        if name == "hand_functional":
            for side, scores in value.items():
                for key in ("tip_pair_vector_error_m", "tip_pair_aperture_error_m", "segment_direction_error_deg"):
                    metrics[f"{side}_{key}"].append(scores[key])
        else:
            metrics[name].append(value)


def run(args, inputs, executor, mapper, start_human, anchor_generation, driver_api):
    root, selection, reader, native_receipt, input_sha = inputs
    window = selection["historical_window"]
    first, end = window["hmb_cutoff_start_ns"], window["hmb_cutoff_stop_exclusive_ns"]
    full, history, step_status, tick_status, reasons, proof_counts = (Counter() for _ in range(6))
    metrics = defaultdict(list)
    observations = deque(maxlen=3)
    nominal_observations = deque(maxlen=3)
    manifest = []
    recovery_intervals = []
    recovery_open = False
    consecutive = 0
    previous_segment = None
    maximum_hand_speed = 0.
    maximum_hand_acceleration = 0.
    minimum_actual_gap = float("inf")
    previous_observation = None
    with ExitStack() as stack:
        updates = stack.enter_context((args.replay / UPDATE_NAME).open(encoding="utf-8"))
        raw = stack.enter_context(gzip.open(args.writer_events, "rt", encoding="utf-8"))
        samples = iter(map(json.loads, stack.enter_context(gzip.open(args.replay / SAMPLE_NAME, "rt", encoding="utf-8"))))
        hands = RecordedHands(updates, raw)
        hands.consume(first)
        with compressed_rows(args.out / "start-events.jsonl.gz") as stream:
            start = stage_start(executor, start_human.registered_wrist, mapper.map(start_human), hands, first, stream)
        write_json(args.out / "start.json", {**start, "scope": SCOPE, "historical_clock_ns": first,
                                            "native_start_sources": hands.latest,
                                            "locked_transform": mapper.world_from_recording.tolist()})
        print(ROOT, start["status"], start["stages"][-1:] or start.get("reason"), flush=True)
        driver = None
        if start["status"] == "START_REACHED":
            ctrl = np.stack([a.ctrlrange for a in executor.robot.actuators])
            position, _ = executor.state()
            driver = driver_api.create(position, ctrl, first)
            stack.callback(driver.close)
        else:
            executor.fault = executor.fault or "START_UNQUALIFIED"
        row_log = stack.enter_context(compressed_rows(args.out / "signed-ticks.jsonl.gz"))
        step_log = stack.enter_context(compressed_rows(args.out / "physical.jsonl.gz"))
        for part in root["hmb_partitions"]:
            data, meta, sources, _ = reader.read(part["key"])
            identity = meta["identity"]
            if (identity["source_manifest_sha256"] != root["manifest_sha256"]
                    or identity["root_episode_id"] != ROOT or identity["development_split"] != "Train"
                    or not np.array_equal(data["tick_ns"], data["cutoff_ns"])
                    or len(data["tick_ns"]) != part["planned_ticks"]):
                raise ValueError("Signed HMB partition source, clock or denominator differs")
            human = SignedHumanPartition(data, meta, sources)
            five = hmb_five_rows(data)
            counts = Counter()
            full.update(partitions=1, plan_ticks=len(five), hmb_joint_valid_ticks=int(data["joint_valid"].sum()),
                        hmb_five_frame_candidate_ticks=int(five.sum()))
            for i, stamp in enumerate(data["tick_ns"]):
                tick = int(stamp)
                signed_hands = partner(next(samples), part["key"], i, tick)
                if not first <= tick < end:
                    continue
                source = human[i]
                mapped = mapper.map(source)
                intents = hand_intents(source, mapper.basis)
                registered = source.registered_wrist if valid_input(data, i) else None
                segment = int(data["segment_id"][i])
                if segment != previous_segment:
                    consecutive = 0
                previous_segment = segment
                expected = first + history["plan_ticks"] * TICK_NS
                cutoff = expected + GRID_TOLERANCE_NS
                if not executor.fault and abs(tick - expected) > GRID_TOLERANCE_NS:
                    executor.fault = "UNBRIDGED_HMB_TIME_GAP"
                if not executor.fault and registered is not None and generation(data, meta, i) != anchor_generation:
                    executor.fault = "UNBRIDGED_HMB_GENERATION"
                strict = at_signed(observations, tick, "available_ns")
                strict_nominal = at_signed(nominal_observations, tick, "control_ns")
                actual, errors = geometry_error(executor.robot, strict, mapped, intents)
                update_metrics(metrics, errors, strict)
                row_status = Counter()
                row_physical = 0
                active_motion = False
                row_contact = row_penetration = row_recovering = False
                first_nominal = None
                for sub in range(SUBSTEPS):
                    time = cutoff + sub * ZOH_NS
                    dispatch = hands.consume(time, driver if not executor.fault else None)
                    result = executor.physical(time, registered, driver, hands.latest.copy(), dispatch,
                                               arm_boundary=sub % ARM_STRIDE == 0,
                                               safety_permission=bool(data["safety_permission"][i]))
                    physical = result.evidence
                    physical.update(partition=part["key"], partition_tick=i, tick_ns=tick, substep=sub)
                    physical["native_driver_last_accepted"] = hands.driver_accepted.copy()
                    if physical.get("q_nominal") is not None:
                        current_nominal = {key: physical[key] for key in ("control_ns", "wuji", "q_marvin_raw",
                                            "q_nominal", "driver_watchdog", "marvin_status", "native_driver_last_accepted")}
                        nominal_observations.append(current_nominal)
                        if sub == 0:
                            first_nominal = current_nominal
                    status = physical["status"]
                    row_status[status] += 1
                    if physical.get("reason"):
                        reasons[physical["reason"]] += 1
                    if physical.get("proof"):
                        proof_counts[physical["proof"]] += 1
                    proof_counts.update(f"trial:{reason}" for reason in physical.get("failed_trial_proofs", ()))
                    row_physical += physical.get("physical_steps", 0)
                    active_motion |= bool(physical.get("command_advanced"))
                    row_recovering |= any(physical.get("rejoining_groups", ()))
                    observation = physical.get("observation")
                    if observation is not None:
                        row_contact |= any(observation["contact"])
                        row_penetration |= observation["penetration_m"] > 0
                        qd = np.asarray(observation["qd_measured"])
                        maximum_hand_speed = max(maximum_hand_speed, float(np.abs(qd[14:]).max()))
                        minimum_actual_gap = min(minimum_actual_gap, observation["minimum_gap_m"])
                        if previous_observation is not None and time == previous_observation["available_ns"]:
                            acceleration = (qd - previous_observation["qd_measured"]) / (ZOH_NS * 1e-9)
                            observation["qdd_measured"] = acceleration.tolist()
                            maximum_hand_acceleration = max(maximum_hand_acceleration, float(np.abs(acceleration[14:]).max()))
                    previous_observation = result.observed
                    if result.observed is not None:
                        observations.append(result.observed)
                    write_row(step_log, physical)
                status = next(status for status in ("FAILED", "UNKNOWN", "FALLBACK", "HOLD", "PARTIAL", "RECOVERING",
                                                     "NOT_EXECUTED", "ACTIVE") if row_status[status])
                if row_recovering and not recovery_open:
                    recovery_intervals.append({"first_signed_tick_ns": tick, "last_signed_tick_ns": tick, "ticks": 0})
                if row_recovering:
                    recovery_intervals[-1]["last_signed_tick_ns"] = tick
                    recovery_intervals[-1]["ticks"] += 1
                recovery_open = row_recovering
                nominal_active = row_status["ACTIVE"] == SUBSTEPS and bool(data["joint_valid"][i])
                consecutive = consecutive + 1 if nominal_active and strict is not None else 0
                is_five = consecutive >= 5 and bool(five[i])
                current = dict(plan_ticks=1, hmb_joint_valid_ticks=int(data["joint_valid"][i]),
                               hmb_five_frame_candidate_ticks=int(five[i]), physical_substeps=row_physical,
                               full_physical_ticks=int(row_physical == SUBSTEPS), strict_feedback_ticks=int(strict is not None),
                               nominal_reference_ticks=int(strict_nominal is not None), active_motion_ticks=int(active_motion),
                               recovering_ticks=int(row_recovering), contact_ticks=int(row_contact),
                               penetration_ticks=int(row_penetration),
                               legal_active_nominal_ticks=int(nominal_active), diagnostic_five_frame_ticks=int(is_five))
                counts.update(current)
                history.update(current)
                step_status.update(row_status)
                tick_status[status] += 1
                target = mapped["robot_morphology_target"]
                write_row(row_log, {"partition": part["key"], "partition_tick": i, "tick_ns": tick,
                                    "control_cutoff_ns": cutoff, "status": status, "substep_status": dict(row_status),
                                    "fault": executor.fault, "source_segment": segment, "history_eligible": is_five,
                                    "joint_valid": bool(data["joint_valid"][i]), "five_frame_candidate": bool(five[i]),
                                    "physical_substeps": row_physical, "active_motion": active_motion,
                                    "recovering": row_recovering, "observed_contact": row_contact,
                                    "observed_penetration": row_penetration,
                                    "source_index": data["source_index"][i, :, 0].tolist(),
                                    "source_capture_bounds_ns": data["capture_bounds_ns"][i].tolist(),
                                    "source_arrival_bounds_ns": data["arrival_bounds_ns"][i].tolist(),
                                    "raw_tracker": serial(mapped["raw_tracker"]),
                                    "raw_manus_local": [serial(value) for value in source.manus_local],
                                    "registered_wrist": serial(source.registered_wrist),
                                    "target_scoring_tcp": serial(mapped["simulation_scoring_tcp"]),
                                    "legacy_morphology_target": {k: serial(v) for k, v in target.items()} if target else None,
                                    "human_functional_intent": {side: intent.evidence() for side, intent in
                                                                  zip(SIDES, intents, strict=True) if intent is not None},
                                    "native_wuji_50hz": signed_hands, "native_nominal": strict_nominal,
                                    "interval_native_nominal": first_nominal,
                                    "observed_at_signed_tick": strict, "actual_geometry": actual, "geometry_error": errors})
            manifest.append({"partition": part["key"], "hmb_planned_ticks": len(five), "historical": dict(counts)})
            print(part["key"], dict(history), flush=True)
        if next(samples, None) is not None:
            raise ValueError("Extra native 50 Hz rows beyond the signed HMB mother source")
        while hands.pending is not None:
            hands.consume(hands.pending[0]["receive_ns"])
        if dict(hands.count) != native_receipt["callback_calls"]:
            raise ValueError("Original writer event denominator differs after complete execution")
    if (full != selection["full_root_denominators"] or any(history[key] != window[key] for key in
            ("plan_ticks", "hmb_joint_valid_ticks", "hmb_five_frame_candidate_ticks"))):
        raise ValueError("Native run changed the signed HMB denominators")
    return {"schema": "s05.rmb.native_root05_candidate.v1", "root": ROOT, "scope": SCOPE,
            "timing_qualification": "RECORDED_EVENT_REPLAY", "historical_ros_schedule": "UNOBSERVED",
            "formal_coverage_credit": False, "start_status": start["status"], "physical_fault": executor.fault,
            "start_rotation": args.rotation, "window": window, "full": dict(full), "historical": dict(history),
            "statuses_signed_50hz": tick_status, "statuses_control_500hz": step_status, "reasons": reasons,
            "candidate_proof_results": proof_counts, "known_global_unreachable_ticks": "NOT_ESTABLISHED",
            "root_technical_gate": "PENDING_INDEPENDENT_REVIEW" if (
                start["status"] == "START_REACHED" and executor.fault is None
                and history["full_physical_ticks"] == window["plan_ticks"]
                and not history["contact_ticks"] and not history["penetration_ticks"]
                and history["legal_active_nominal_ticks"] >= .85 * window["hmb_joint_valid_ticks"]
                and history["diagnostic_five_frame_ticks"] >= .70 * window["hmb_five_frame_candidate_ticks"]) else "BLOCKED",
            "proof_budget": PROOF | {"unchanged_hold_escalation_max_depth": args.hold_depth},
            "clearance_m": executor.robot.clearance_m,
            "peak_hand_speed_rad_s": maximum_hand_speed if history["physical_substeps"] else None,
            "peak_contiguous_hand_acceleration_rad_s2": maximum_hand_acceleration if history["physical_substeps"] > 1 else None,
            "min_observed_clearance_m": minimum_actual_gap if np.isfinite(minimum_actual_gap) else None,
            "native_events": dict(hands.count), "input_native_sha256": input_sha, "partitions": manifest,
            "recovery_intervals": recovery_intervals,
            "statistics_at_strict_signed_tick": {name: {"ticks": len(values), "p50_p95_p99":
                np.percentile(values, [50, 95, 99], axis=0).tolist()} for name, values in metrics.items()},
            "clock": {"hmb_ns": TICK_NS, "marvin_ns": ZOH_NS * ARM_STRIDE, "physics_ns": ZOH_NS,
                      "actuation_grid_lead_offset_ns": GRID_TOLERANCE_NS,
                      "planned_physics_seconds": history["plan_ticks"] * TICK_NS * 1e-9,
                      "signed_window_seconds": (end - first) * 1e-9,
                      "signed_feedback_rule": "latest fault-free observation at or before signed HMB tick, less than 2 ms old"},
            "artifact_sha256": {name: file_sha(args.out / name) for name in
                                 ("start.json", "start-events.jsonl.gz", "signed-ticks.jsonl.gz", "physical.jsonl.gz")}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "cohort", "model", "model-receipt", "frames", "bridge", "config", "phase1",
                "replay", "writer-events", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--rotation", choices=("fixed", "root05-diagnostic-yaw"), default="fixed")
    parser.add_argument("--hold-depth", type=int, choices=(HOLD_MAX_DEPTH, 32), default=HOLD_MAX_DEPTH)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    asset_sha = {name: file_sha(getattr(args, name.replace("-", "_")))
                 for name in ("plan", "model-receipt", "bridge", "config", "frames")}
    if (asset_sha["plan"] != ROOT_FIVE_PLAN_SHA or asset_sha["model-receipt"] != EXACT_MODEL_RECEIPT_SHA
            or asset_sha["bridge"] != MARVIN_BRIDGE_SHA or asset_sha["config"] != MARVIN_CONFIG_SHA):
        raise ValueError("Require the preregistered Root05 plan, model and verified native Marvin ABI")
    plan = json.loads(args.plan.read_bytes())
    if asset_sha["frames"] != plan["shared_frames_sha256"]:
        raise ValueError("Signed engineering attachment differs")
    selection, = [row for row in check_scope(plan) if row["root"] == ROOT]
    roots, reader, cohort_sha = train_reader(args.cohort, DOCS, None)
    if cohort_sha != plan["cohort_sha256"]:
        raise ValueError("Signed cohort identity differs")
    root, = [row for row in roots if row["root"] == ROOT]
    anchor_path = args.plan.parent / selection["anchor_path"]
    if file_sha(anchor_path) != selection["anchor_sha256"]:
        raise ValueError("Signed original START anchor differs")
    anchor = json.loads(anchor_path.read_bytes())
    identity = json.loads(args.model_receipt.read_bytes())["model_identity"]["signed"]
    robot = verified_robot(args.model, SIGNED_SHA, identity)
    hand_aliases = [actuator.name for actuator in robot.actuators[14:]]
    receipt, hashes = load_native(args.replay, args.writer_events, hand_aliases)
    anchor_data, anchor_meta, anchor_sources, _ = reader.read(anchor["partition"])
    i = anchor["partition_tick"]
    start_human = SignedHumanPartition(anchor_data, anchor_meta, anchor_sources)[i]
    if (not valid_input(anchor_data, i) or start_human.registered_wrist is None
            or not np.allclose(start_human.registered_wrist, anchor["registered_wrist_start_h"], atol=1e-6)
            or int(anchor_data["tick_ns"][i]) != selection["historical_window"]["hmb_cutoff_start_ns"]):
        raise ValueError("START does not bind the valid original signed anchor")
    frames = read_frames(args.frames)
    home = robot.geometry(robot.home)
    frames[0] = lock_registered_start(start_human.registered_wrist, palm_poses(home),
                                      align_yaw=args.rotation == "root05-diagnostic-yaw")
    mapper = SimulationIntent(frames[0], home, proxy_from_model_palm=frames[3:5])
    args.out.mkdir(exist_ok=False)
    driver, build = build_driver(args.phase1, args.out / "driver-build")
    if driver.hand_aliases != hand_aliases:
        raise ValueError("Native C++ driver aliases differ from signed MuJoCo transmissions")
    provenance = {"scope": SCOPE, "root": ROOT, "start_rotation": args.rotation,
                  "native_driver": build, "native_driver_controls": controls(driver),
                  "asset_sha256": {**asset_sha, "cohort": cohort_sha, "anchor": file_sha(anchor_path)},
                  "native_event_sha256": hashes, "robot_model_servo": signature(robot, ServoProfile()),
                  "implementation": implementation() | {"native_root05_builder": file_sha(Path(__file__))},
                  "group_joint_names": dict(zip(GROUPS, robot.groups, strict=True))}
    with TeleopNative(args.bridge, args.config, args.phase1) as kernel:
        executor = NativeLockstep(robot, NativeArmsAndStart(robot, kernel, frames), hold_depth=args.hold_depth)
        write_json(args.out / "preflight.json", provenance)
        if args.preflight_only:
            return
        result = run(args, (root, selection, reader, receipt, hashes), executor, mapper, start_human,
                     generation(anchor_data, anchor_meta, i), driver)
    write_json(args.out / "receipt.json", result | provenance)
    print(result["root_technical_gate"], result["historical"], flush=True)


if __name__ == "__main__":
    main()
