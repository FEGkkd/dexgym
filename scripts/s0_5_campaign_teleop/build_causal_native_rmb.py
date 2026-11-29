#!/usr/bin/env python3
"""Build one signed root of the causal native simulation reference candidate."""

import argparse
from collections import Counter, deque
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np

from dexgym.tasks.direct.wholebody_s05.hmb_reader import HMBReader, SIMULATED, VERSION_FIELDS
from dexgym.tasks.direct.wholebody_s05.v1.rmb import human_motion_features as features
from dexgym.tasks.direct.wholebody_s05.v1.rmb import home_anchored_intent, offline_nominal, schema, teleop_native
from dexgym.tasks.direct.wholebody_s05.v1.rmb.home_anchored_intent import lock_registered_start
from dexgym.tasks.direct.wholebody_s05.v1.rmb.offline_nominal import OfflineNominalStatus as Status
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import TICK_NS, file_sha, write_json, write_partition
from dexgym.tasks.direct.wholebody_s05.v1.rmb.teleop_native import TeleopNative
from hmb_cohort import IDENTITIES, INPUT_ROLES
from home_anchored_start_anchor import PRIMARY, anchor_rows, hmb_five_rows, stable_window
from native_event_replay import compressed_rows, event_order, loaded_wuji, read_rows, write_row
from parity_wuji_probe import DEFAULT_CONFIGS, REVISION, NativePair, Output, checked_source, native_build, profile
from prepare_start_handoff import read_identity
from replay_home_anchored_pilot import palm_poses, read_frames
from swept_live_guard import EXACT_MODEL_RECEIPT_SHA, SIGNED_SHA, verified_robot


DOCS = Path(__file__).resolve().parents[2] / "docs/s0-5"
FRAME_SHA = "a7225c31008b4088f86b2003ae326c9504ce969333acfd0fe0d2d2d68d425da4"
MARVIN_BRIDGE_SHA = "510b1f10620ac69aa277d85e3399921a9050521aee10b934b62502dbd09ee5d4"
WUJI_PARITY_SHA = "e2e660632571ab008c23f24198922389c152c333587e0df3e580cb7fb0f8eb25"
WUJI_PARITY_PATH = "campaign/evidence/native-intent-root05/native-event-replay-summary.json"
SCHEMA = "s05.native_causal_rmb_candidate.v1"
SIDES = ("left", "right")
ZOH_NS = 2_000_000
ARM_NS = 4_000_000
SUBSTEPS = TICK_NS // ZOH_NS
ACTIVE = (Status.ACTIVE, Status.LIMITED_ACTIVE)
GROUPS = (slice(0, 7), slice(7, 14), slice(14, 34), slice(34, 54))
GROUP_SIZES = (7, 7, 20, 20)


class RecordedWuji(NativePair):
    def reset_side(self, side):
        output = Output()
        if self.library.s05_wuji_probe_reset(self.handles[side], True, output):
            raise RuntimeError(output.error.decode())


class HandStream:
    """Advance complete writer histories on the original recorder clock."""

    def __init__(self, native, rows, trace, origin, delay_ns, max_age_ns, assets):
        self.native, self.rows, self.trace = native, iter(rows), trace
        self.origin, self.delay_ns, self.max_age_ns = origin, delay_ns, max_age_ns
        self.assets = [assets[f"manus_{side}"] for side in SIDES]
        self.pending = next(self.rows, None)
        if self.pending is None:
            raise ValueError("No recorded MANUS writer events")
        self.clock_offset = min(0, self.pending["receive_ns"])
        self.last_order = self.last_cutoff = None
        self.last_side = [None, None]
        self.latest = [None, None]
        self.counts, self.stages, self.resets = Counter(), Counter(), Counter()

    def consume(self):
        event = self.pending
        side = SIDES.index(event["side"])
        receive = event["receive_ns"]
        asset = self.assets[side]
        order = event_order(event)
        physical = event["physical_message"]
        previous = self.last_side[side]
        topology = event["topology_id"]
        if previous is not None and event["geometry_issues"]:
            topology = previous[0][2]
        generation = event["source_instance"], event["glove_id"], topology
        if (type(receive) is not int or receive != event["collector_mono_ns"] - self.origin
                or (self.last_order is not None and order <= self.last_order)
                or event["asset_id"] != asset["asset_id"] or event["asset_sha256"] != asset["sha256"]
                or physical != 2 * self.counts[event["side"]]
                or (previous is not None and generation[0] == previous[0][0]
                    and event["writer_sequence"] <= previous[1])):
            raise ValueError(f"Unexpected raw MANUS identity, source order or clock at {event['source_index']}")
        if previous is not None and generation != previous[0]:
            self.native.reset_side(side)
            self.latest[side] = None
            self.resets[event["side"]] += 1
        self.last_order = order
        self.last_side[side] = generation, event["writer_sequence"]
        result = self.native.step(event, receive - self.clock_offset, reconstructed=True, gate_open=True)
        ordinal = sum(self.counts.values())
        self.counts[event["side"]] += 1
        self.stages[f"{event['side']}/{result['stage']}"] += 1
        evidence = {key: event[key] for key in ("source_index", "side", "source_instance", "writer_sequence",
                    "asset_sha256", "physical_message", "topology_id", "receive_ns", "collector_mono_ns")}
        evidence.update(result, ordinal=ordinal, available_ns=receive + self.delay_ns)
        write_row(self.trace, evidence)
        if result["published"]:
            values = np.asarray([result["raw_rad"], result["filtered_rad"]], dtype=np.float32)
            if values.shape != (2, 20) or not np.isfinite(values).all():
                raise ValueError(f"Nonfinite native Wuji publication at {event['source_index']}")
            self.latest[side] = (ordinal, receive, values)
        self.pending = next(self.rows, None)

    def at(self, cutoff):
        if self.last_cutoff is not None and cutoff < self.last_cutoff:
            raise ValueError("MANUS sampling cutoff receded")
        while self.pending is not None and self.pending["receive_ns"] + self.delay_ns <= cutoff:
            self.consume()
        self.last_cutoff = cutoff
        return [sample if sample is not None and cutoff - sample[1] <= self.max_age_ns else None
                for sample in self.latest]

    def finish(self):
        while self.pending is not None:
            self.consume()


class StartLatch:
    """Use the earliest stable trailing window of one observed source generation."""

    def __init__(self, home_proxy):
        self.home = home_proxy
        self.window = deque(maxlen=PRIMARY.ticks)
        self.versions = [None] * len(INPUT_ROLES)
        self.generation = 0
        self.transform = None
        self.anchors = []
        self.reasons = Counter()

    def observe(self, row, versions):
        changed = any(new is not None and old is not None and any(
            value is not None and prior is not None and value != prior
            for value, prior in zip(new, old, strict=True))
            for new, old in zip(versions, self.versions, strict=True))
        if changed:
            self.generation += 1
            self.transform = None
            self.window.clear()
        for side, new in enumerate(versions):
            if new is not None:
                old = self.versions[side]
                if old is not None and new[0] == old[0]:
                    new = tuple(prior if value is None else value for value, prior in zip(new, old, strict=True))
                self.versions[side] = new
        if self.transform is None:
            # The signed block/segment IDs describe HMB training support. The native
            # continuity witness is the versioned streams and their monotonically timed poses.
            self.window.append(replace(row, part="source_generation", segment=0, versions=tuple(self.versions)))
            if len(self.window) == PRIMARY.ticks:
                stats, reason = stable_window(list(self.window), PRIMARY)
                self.reasons[reason] += 1
                if stats is not None:
                    try:
                        self.transform = lock_registered_start(row.wrists, self.home, align_yaw=True)
                    except ValueError:
                        self.reasons["UNDEFINED_HORIZONTAL_WRIST_BASELINE"] += 1
                    if self.transform is not None:
                        mapped = self.transform @ row.wrists
                        np.testing.assert_allclose(np.linalg.inv(mapped[0]) @ mapped[1],
                                                   np.linalg.inv(row.wrists[0]) @ row.wrists[1], atol=1e-10)
                        np.testing.assert_allclose(mapped[:, :3, 3].mean(0), self.home[:, :3, 3].mean(0), atol=1e-10)
                        self.anchors.append({**stats, "partition": row.part, "partition_tick": row.tick,
                                             "generation": self.generation, "source_vectors": self.versions.copy(),
                                             "window_first_identity": [self.window[0].time, self.window[0].samples],
                                             "recording_to_world": self.transform.tolist(),
                                             "anchor_wrist_registered": row.wrists.tolist(),
                                             "anchor_wrist_world": mapped.tolist()})
        return changed


def versions_at(data, sources, i):
    indices = data["source_index"][i, :4, 0]
    return tuple((sources[index]["record"]["source_instance"],
                  *(sources[index][key] for key in VERSION_FIELDS)) if index >= 0 else None
                 for index in indices)


def wrist_at(data, sources, i):
    """Read only the signed registered endpoints already available at this cutoff."""
    cutoff = data["cutoff_ns"][i]
    indices = data["source_index"][i, 2:4, 0]
    if (not data["safety_permission"][i] or not data["pose_valid"][i, 2:4].all()
            or not data["node_mask"][i, 2:4, 0].all() or np.any(indices < 0)):
        return None
    if (np.any(data["capture_bounds_ns"][i, 2:4, 1] > cutoff)
            or np.any(data["arrival_bounds_ns"][i, 2:4, 1] > cutoff)
            or any(sources[index]["recorded_frame"] != "openvr_world" for index in indices)):
        raise ValueError("Registered wrist endpoint does not belong to the signed causal clock/frame")
    return home_anchored_intent._registered_pair(data["pose"][i, 2:4, 0])


class NominalTimeline:
    """Advance Marvin at 250 Hz and hold native Wuji outputs at causal cutoffs."""

    def __init__(self, robot, kernel, frames, hands, age_ns):
        self.robot, self.hands, self.age_ns = robot, hands, age_ns
        self.frames = frames.copy()
        self.arm = offline_nominal.OfflineTeleopNominal(robot, kernel, SimpleNamespace(reset=lambda: None), frames)
        self.command = robot.home.copy()
        self.branch = None
        self.target = self.target_time = self.target_age = None
        self.active = self.permission = False
        self.arm_ns = -1
        self.arm_result = None
        self.arm_codes = np.full(2, Status.INPUT_MISSING, dtype=np.uint16)
        self.arm_counts = Counter()
        self.grid = 0
        self.recent = deque(maxlen=SUBSTEPS)

    def set_target(self, tick, target, age, *, permission, transform, new_generation):
        if new_generation:
            self.active = False
            self.arm_codes.fill(Status.INPUT_MISSING)
            self.arm_result = None
            self.arm_ns = -1
        if transform is not None and not self.active:
            self.frames[0] = transform
            self.arm.set_frames(self.frames)
            self.branch = self.arm.reset(self.command)
            self.active = True
        self.target, self.target_time, self.target_age = target, tick, age
        self.permission = permission

    def arm_target(self, cutoff):
        if (not self.active or self.target is None or not self.permission
                or cutoff - self.target_time + self.target_age > self.age_ns):
            return None
        return self.target

    def update_arm(self, cutoff):
        goal = self.arm_target(cutoff)
        self.arm_ns = cutoff if self.active else -1
        if goal is None:
            self.arm_result = None
            self.arm_codes.fill(Status.INPUT_MISSING)
        else:
            current = self.arm.propose(goal, self.command, self.command, self.branch,
                                       hand_axes=np.zeros(40, dtype=bool))
            self.arm_result = current
            self.arm_codes = current.status[:2].copy()
            self.command[:14] = current.q_requested[:14]
            self.branch = current.q_branch
        self.arm_counts.update(Status(code).name for code in self.arm_codes)

    def sample(self, cutoff):
        samples = self.hands.at(cutoff)
        hand_codes = np.full(2, Status.INPUT_MISSING, dtype=np.uint16)
        for side, sample in enumerate(samples):
            if not self.active or not self.permission:
                continue
            if sample is None:
                hand_codes[side] = Status.WUJI_SDK_HOLD
                continue
            q = sample[2][1]
            group = GROUPS[side + 2]
            clipped = np.clip(q.astype(float), self.robot.bounds[group, 0], self.robot.bounds[group, 1])
            self.command[group] = clipped
            hand_codes[side] = Status.LIMITED_ACTIVE if np.any(np.abs(clipped - q) > 1e-9) else Status.ACTIVE
        codes = np.r_[self.arm_codes, hand_codes]
        if self.arm_target(cutoff) is None:
            codes[:2] = Status.INPUT_MISSING
        return (self.command.astype(np.float32), np.repeat(np.isin(codes, ACTIVE), GROUP_SIZES),
                codes, samples)

    def advance(self, tick, *, inclusive):
        while self.grid < tick or (inclusive and self.grid == tick):
            if self.grid % ARM_NS == 0:
                self.update_arm(self.grid)
            q, mask, codes, _ = self.sample(self.grid)
            self.recent.append((self.grid, q, mask, codes))
            self.grid += ZOH_NS


def fields_for(data):
    n = len(data["tick_ns"])
    fields = {"tick_ns": data["tick_ns"], "cutoff_ns": data["cutoff_ns"], "segment": data["segment_id"],
              "joint_valid": data["joint_valid"], "five_frame_candidate": hmb_five_rows(data),
              "safety_permission": data["safety_permission"], "stream_valid": data["pose_valid"][:, :4],
              "stream_age_ns": data["age_ns"][:, :4], "stream_age_mask": data["age_ns"][:, :4] >= 0,
              "root_tick_index": np.zeros(n, dtype=np.int64), "generation": np.zeros(n, dtype=np.int32),
              "start_active": np.zeros(n, dtype=bool), "nominal_valid": np.zeros(n, dtype=bool),
              "human_world_from_recording": np.broadcast_to(np.eye(4), (n, 4, 4)).copy(),
              "native_status": np.zeros((n, 4), dtype=np.uint16),
              "nominal_available_ns": np.full(n, -1, dtype=np.int64),
              "nominal_arm_available_ns": np.full(n, -1, dtype=np.int64),
              "nominal_substep_ns": np.full((n, SUBSTEPS), -1, dtype=np.int64),
              "nominal_substep_status": np.zeros((n, SUBSTEPS, 4), dtype=np.uint16),
              "nominal_substep_clock_mask": np.zeros((n, SUBSTEPS), dtype=bool),
              "native_wuji_event_ordinal": np.full((n, 2), -1, dtype=np.int64),
              "native_wuji_receive_ns": np.full((n, 2), -1, dtype=np.int64),
              "native_wuji_available_ns": np.full((n, 2), -1, dtype=np.int64),
              "native_marvin_safety_code": np.zeros((n, 2), dtype=np.int32),
              "native_marvin_accepted": np.zeros((n, 2), dtype=bool),
              "native_marvin_ik_accepted": np.zeros((n, 2), dtype=bool),
              "native_marvin_rate_limited": np.zeros((n, 2), dtype=bool),
              "native_marvin_workspace_projected": np.zeros((n, 2), dtype=bool),
              "native_marvin_pair_hard_fault": np.zeros(n, dtype=bool)}
    for key in ("source_index", "capture_bounds_ns", "arrival_bounds_ns", "reason_code", *VERSION_FIELDS):
        fields[f"hmb_{key}"] = data[key]
    for key, shape in (("q_nominal", (54,)), ("qd_nominal", (54,)),
                       ("q_nominal_substep", (SUBSTEPS, 54)), ("native_wuji_raw", (2, 20)),
                       ("native_wuji_filtered", (2, 20)), ("native_marvin_ik", (2, 7)),
                       ("native_marvin_tcp_target", (2, 4, 4))):
        fields[key] = np.zeros((n, *shape), dtype=np.float32)
        mask_shape = (2,) if key == "native_marvin_tcp_target" else shape
        fields[f"{key}_mask"] = np.zeros((n, *mask_shape), dtype=bool)
    return fields


def fill_nominal(fields, i, timeline, tick, q, mask, codes, samples):
    fields["q_nominal"][i], fields["q_nominal_mask"][i], fields["native_status"][i] = q, mask, codes
    fields["nominal_available_ns"][i], fields["nominal_arm_available_ns"][i] = tick, timeline.arm_ns
    fields["nominal_valid"][i] = bool(mask.all() and fields["joint_valid"][i])
    for j, (time, held, valid, group_code) in enumerate(timeline.recent, start=SUBSTEPS - len(timeline.recent)):
        fields["nominal_substep_ns"][i, j] = time
        fields["nominal_substep_clock_mask"][i, j] = True
        fields["nominal_substep_status"][i, j] = group_code
        fields["q_nominal_substep"][i, j], fields["q_nominal_substep_mask"][i, j] = held, valid
    for side, sample in enumerate(samples):
        if sample is None:
            continue
        ordinal, receive, (raw, filtered) = sample
        fields["native_wuji_event_ordinal"][i, side] = ordinal
        fields["native_wuji_receive_ns"][i, side] = receive
        fields["native_wuji_available_ns"][i, side] = receive + timeline.hands.delay_ns
        for key, value in (("native_wuji_raw", raw), ("native_wuji_filtered", filtered)):
            fields[key][i, side], fields[f"{key}_mask"][i, side] = value, True
    arm = timeline.arm_result
    if arm is not None:
        fields["native_marvin_pair_hard_fault"][i] = arm.hard_fault
        fields["native_marvin_tcp_target"][i] = arm.native_tcp_target
        fields["native_marvin_tcp_target_mask"][i] = True
        for side, result in enumerate(arm.native_arms):
            fields["native_marvin_safety_code"][i, side] = result.safety_code
            for key in ("accepted", "ik_accepted", "rate_limited", "workspace_projected"):
                attr = "ik_target_accepted" if key == "ik_accepted" else key
                fields[f"native_marvin_{key}"][i, side] = getattr(result, attr)
            if result.ik_target_accepted and np.isfinite(result.joint_candidate).all():
                fields["native_marvin_ik"][i, side] = result.joint_candidate
                fields["native_marvin_ik_mask"][i, side] = True


def signed_features(fields, robot, calibration):
    states = [robot.geometry(q) for q in fields["q_nominal"]]
    inverse_attachment = np.linalg.inv(calibration["proxy_from_model_palm"])
    wrists = np.stack([palm_poses(g) @ inverse_attachment for g in states])
    groups = fields["q_nominal_mask"][:, [0, 7, 14, 34]]
    arms, hands = groups[:, :2], groups[:, 2:]
    local_mask = np.broadcast_to(hands[..., None, None], (*hands.shape, 5, 4))
    tip_mask = np.broadcast_to((arms & hands)[..., None], (*hands.shape, 5))
    geometry = features.robot_motion_features(
        wrists[..., :3, 3], wrists[..., :3, :3], np.stack([g.local for g in states]),
        np.stack([g.tips for g in states]), model_palm_from_hand=calibration["model_palm_from_hand"],
        hand_scale_m=calibration["hand_scale_m"], pair_scale_m=calibration["pair_scale_m"],
        wrist_xyz_mask=arms, wrist_rotation_mask=arms, landmark_mask=local_mask, world_tip_mask=tip_mask)
    geometry.update(scoring_tcp_xyz=np.stack([g.wrists for g in states]),
                    scoring_tcp_rotation=np.stack([g.rotations for g in states]),
                    scoring_tcp_xyz_mask=arms, scoring_tcp_rotation_mask=arms)
    return geometry


def calibrate(robot, frames):
    home = robot.geometry(robot.home)
    attachment = frames[3:5]
    home_proxy = palm_poses(home) @ np.linalg.inv(attachment)
    basis = features.landmark_basis(home.local)
    proxy_from_hand = attachment.copy()
    proxy_from_hand[:, :3, :3] = attachment[:, :3, :3] @ basis
    scales, pair = features.reference_scales(home.local, home_proxy[:, :3, 3])
    return {"proxy_from_model_palm": attachment, "model_palm_from_hand": basis,
            "proxy_from_hand": proxy_from_hand, "hand_scale_m": scales, "pair_scale_m": pair,
            "signed_home_proxy": home_proxy, "native_frames": frames}


def checked_inputs(args):
    cohort, root, cohort_sha, assets, origin, end = read_identity(args.cohort, args.root)
    audit_sha = file_sha(args.event_audit)
    audit = json.loads(args.event_audit.read_bytes())
    events_sha = file_sha(args.events)
    if (audit["schema"] != "s05.teleop.parity_manus_events.v1" or audit["root"] != args.root
            or audit["cohort_sha256"] != cohort_sha or audit["signed_identities"] != cohort["identity_sha256"]
            or audit["source_manifest_sha256"] != root["manifest_sha256"]
            or audit["collector_origin_mono_ns"] != origin or audit["capture_end_mono_ns"] != end
            or audit["artifact_sha256"]["manus-events.jsonl"] != events_sha
            or any(audit["manus_assets"][role][key] != assets[role][key] for role in ("manus_left", "manus_right")
                   for key in ("sha256", "asset_id", "bytes"))):
        raise ValueError("MANUS event archive does not match signed root and HMB lineage")
    evidence = args.docs / "evidence"
    reader = HMBReader(args.hmb_manifest or evidence / IDENTITIES["hmb_manifest"][0],
                       evidence / IDENTITIES["plan"][0], evidence / IDENTITIES["config"][0],
                       args.hmb_products or cohort["signed_hmb_ubuntu_products"], root["split"], SIMULATED)
    if reader.frozen_parameters["arrival_delay_ns"] != audit["hmb_arrival_delay_ns"]:
        raise ValueError("Native event and signed HMB availability delay differ")
    if file_sha(args.model_receipt) != EXACT_MODEL_RECEIPT_SHA or file_sha(args.frames) != FRAME_SHA:
        raise ValueError("Model and frame receipts must match the signed native assets")
    if file_sha(args.bridge) != MARVIN_BRIDGE_SHA:
        raise ValueError("Marvin bridge must match the verified native ABI2 build")
    model_identity = json.loads(args.model_receipt.read_bytes())["model_identity"]["signed"]
    robot = verified_robot(args.model, SIGNED_SHA, model_identity)
    return root, reader, assets, audit, robot, {"cohort_sha256": cohort_sha, "event_audit_sha256": audit_sha,
                                                 "events_sha256": events_sha}


def load_wuji_assets(args):
    for path in DEFAULT_CONFIGS:
        checked_source(args.teleop, path)
    configs, config_sha = profile(args.teleop, None)
    parity_path = args.docs / WUJI_PARITY_PATH
    if file_sha(parity_path) != WUJI_PARITY_SHA:
        raise ValueError("Native Wuji archived parity receipt changed")
    baseline = json.loads(parity_path.read_bytes())
    if (list(baseline["profile_by_side"].values()) != configs
            or file_sha(args.wuji) != baseline["provenance"]["wuji_release"]["library_sha256"]):
        raise ValueError("Wuji profile or SDK release differs from the established native parity run")
    if args.wuji_bridge is None:
        bridge, provenance = native_build(args.teleop, args.out / "wuji-build", args.cxx, args.wuji)
    else:
        bridge = args.wuji_bridge
        provenance = baseline["provenance"]
        if file_sha(bridge) != provenance["bridge_sha256"]:
            raise ValueError("Prebuilt Wuji callback differs from the verified parity bridge")
        for name in provenance["source_sha256"]:
            checked_source(args.teleop, Path(name))
    return bridge, configs, {"wuji_bridge_sha256": file_sha(bridge), "wuji_profile_sha256": config_sha,
                             "wuji_parity_receipt_sha256": WUJI_PARITY_SHA,
                             "wuji_source": {key: provenance[key] for key in ("source_sha256", "wrapper_cpp_sha256",
                                             "python_sha256", "instrumented_callback_sha256", "wuji_release")}}


def build_part(part, reader, timeline, start, calibration, robot, previous, offset, histories):
    data, metadata, sources, _ = reader.read(part["key"])
    fields = fields_for(data)
    n = len(fields["tick_ns"])
    if n != part["planned_ticks"] or not np.array_equal(data["cutoff_ns"], fields["tick_ns"]):
        raise ValueError(f"Candidate partition does not match its signed grid: {part['key']}")
    fields["root_tick_index"][:] = np.arange(offset, offset + n)
    fields["collector_tick_ns"] = fields["tick_ns"] + timeline.hands.origin
    fields["collector_cutoff_ns"] = fields["cutoff_ns"] + timeline.hands.origin
    # Use HMB's verified source rows and established robot-independent stability thresholds.
    for i, row in enumerate(anchor_rows(data, metadata, sources, part["key"],
                                        np.broadcast_to(np.eye(4), (2, 4, 4)), np.iinfo(np.int64).max,
                                        require_segment=False)):
        tick = int(fields["tick_ns"][i])
        if tick < 0 or (previous is not None and tick <= previous[0]):
            raise ValueError("Signed HMB row order receded")
        timeline.advance(tick, inclusive=False)
        changed = start.observe(row, versions_at(data, sources, i))
        active = start.transform is not None
        fields["start_active"][i], fields["generation"][i] = active, start.generation
        if active:
            fields["human_world_from_recording"][i] = start.transform
        target = wrist_at(data, sources, i)
        age = int(data["age_ns"][i, 2:4].max()) if target is not None else 0
        timeline.set_target(tick, target, age, permission=bool(fields["safety_permission"][i]),
                            transform=start.transform, new_generation=changed)
        timeline.advance(tick, inclusive=True)
        q, mask, codes, samples = timeline.sample(tick)
        fill_nominal(fields, i, timeline, tick, q, mask, codes, samples)
        if previous is not None and tick - previous[0] == TICK_NS and start.generation == previous[1]:
            usable = mask & previous[3]
            fields["qd_nominal_mask"][i] = usable
            fields["qd_nominal"][i, usable] = (q[usable] - previous[2][usable]) / (TICK_NS * 1e-9)
        previous = tick, start.generation, q, mask
    human = features.DirectHumanMotionPartition(data, metadata, sources, fields["human_world_from_recording"],
        proxy_from_hand=calibration["proxy_from_hand"], hand_scale_m=calibration["hand_scale_m"],
        pair_scale_m=calibration["pair_scale_m"], start_active=fields["start_active"]).extract()
    nominal = signed_features(fields, robot, calibration)
    for prefix, values in (("human", human), ("nominal", nominal)):
        values.update(histories[prefix].extend(values, fields["tick_ns"], fields["segment"], fields["generation"],
                                              boundary_continues=True))
        fields.update({f"{prefix}_{key}": value for key, value in values.items()})
    return fields, previous


def run(args):
    root, reader, assets, audit, robot, identity = checked_inputs(args)
    if subprocess.check_output(["git", "-C", str(args.teleop), "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("Teleop must be checked out at its pinned native reference revision")
    args.out.mkdir(exist_ok=False, parents=True)
    bridge, configs, native_identity = load_wuji_assets(args)
    frames = read_frames(args.frames)
    calibration = calibrate(robot, frames)
    start = StartLatch(calibration["signed_home_proxy"])
    native = RecordedWuji(bridge, configs)
    trace_path = args.out / "native-wuji-events.jsonl.gz"
    partitions, denominator, counts = [], Counter(), Counter()
    previous, offset = None, 0
    histories = {key: features.CausalMotionHistory() for key in ("human", "nominal")}
    try:
        joint_names = [name for side in native.joint_names() for name in side]
        hand_actuators = robot.actuators[14:]
        if joint_names != [actuator.name for actuator in hand_actuators]:
            raise ValueError("Native Wuji aliases differ from the signed hand actuator order")
        native_identity["wuji_actuator_to_model_joint"] = [
            {"actuator": alias, "joint": joint} for alias, joint in zip(joint_names, robot.names[14:], strict=True)]
        native_identity["loaded_wuji"] = loaded_wuji(args.wuji.resolve())
        with TeleopNative(args.bridge, args.marvin_config, args.teleop) as kernel, compressed_rows(trace_path) as trace:
            hands = HandStream(native, read_rows(args.events), trace, audit["collector_origin_mono_ns"],
                               audit["hmb_arrival_delay_ns"], reader.frozen_parameters["age_ns"], assets)
            timeline = NominalTimeline(robot, kernel, frames, hands, reader.frozen_parameters["age_ns"])
            for part in root["hmb_partitions"]:
                fields, previous = build_part(part, reader, timeline, start, calibration, robot, previous, offset, histories)
                n = len(fields["tick_ns"])
                offset += n
                directory = Path("partitions", f"{len(partitions):04d}")
                arrays = write_partition(args.out / directory, fields)
                partitions.append({"key": part["key"], "path": directory.as_posix(), "arrays": arrays,
                                   "rows": n, "source_manifest_sha256": part["partition_manifest_sha256"]})
                denominator.update(planned_ticks=n, joint_valid_ticks=int(fields["joint_valid"].sum()),
                                   five_frame_ticks=int(fields["five_frame_candidate"].sum()))
                counts.update(start_active=int(fields["start_active"].sum()),
                              nominal_valid=int(fields["nominal_valid"].sum()))
                print(f"NATIVE_REFERENCE {root['root']} {offset}/{root['planned_ticks']}", flush=True)
            hands.finish()
    finally:
        native.close()
    expected = audit["hmb"]["full_root"]
    if (dict(denominator) != {key: expected[key] for key in denominator}
            or denominator["planned_ticks"] != root["planned_ticks"]
            or dict(hands.counts) != {side: audit["events"][side]["events"] for side in SIDES}):
        raise ValueError("Candidate changed the original HMB or MANUS event denominators")
    paths = (Path(__file__), Path(features.__file__), Path(home_anchored_intent.__file__),
             Path(offline_nominal.__file__), Path(teleop_native.__file__), Path(schema.__file__),
             *(Path(__file__).with_name(name) for name in ("home_anchored_start_anchor.py", "parity_wuji_probe.py",
               "parity_wuji_probe.cpp", "native_event_replay.py", "parity_manus_events.py")))
    receipt = {"schema": SCHEMA, "scope": "CANDIDATE", "training_authority": False,
               "formal_coverage_credit": False, "root": args.root, "split": root["split"],
               "source_manifest_sha256": root["manifest_sha256"], "signed_model_sha256": SIGNED_SHA,
               "source_identities": {key: entry[1] for key, entry in IDENTITIES.items()},
               "joint_names": robot.names, "signed_home_q": robot.home.tolist(),
               "planned_ticks": int(root["planned_ticks"]), "denominators": denominator,
               "row_counts": counts, "partitions": partitions,
               "start": {"rule": asdict(PRIMARY), "status": "LOCKED" if start.anchors else "START_UNQUALIFIED",
                         "rotation": "COMMON_YAW_ALIGN_SIGNED_HOME_WRIST_LINE_AFTER_VIRTUAL_ROTATION",
                         "wrist_scope": "WRIST_PROXY_ONLY", "anatomical_mount_status": "UNKNOWN",
                         "anchors": start.anchors, "window_attempts": start.reasons},
               "calibration": {key: np.asarray(value).tolist() for key, value in calibration.items()},
               "timing": {"scope": "RECORDED_EVENT_REPLAY", "historical_teleop_callback_clock": "UNOBSERVED",
                          "collector_origin_mono_ns": audit["collector_origin_mono_ns"],
                          "capture_end_mono_ns": audit["capture_end_mono_ns"],
                          "capture_interval_realtime_ns": root["interval_ns"], "hmb_period_ns": TICK_NS,
                          "marvin_period_ns": ARM_NS, "hand_hold_period_ns": ZOH_NS,
                          "hand_available_delay_ns": audit["hmb_arrival_delay_ns"],
                          "hand_last_publication_max_age_ns": reader.frozen_parameters["age_ns"],
                          "nominal_substeps": "recent grid cutoffs at or before the signed HMB tick"},
               "native": {"teleop_revision": REVISION, "status_codes": {value.name: int(value) for value in Status},
                          "status_group_order": ["left_arm", "right_arm", "left_hand", "right_hand"],
                          "marvin_codes_250hz": timeline.arm_counts, "wuji_events": hands.counts,
                          "wuji_event_stages": hands.stages, "wuji_side_generation_resets": hands.resets,
                          **native_identity},
               "identity": {**identity, "frames_sha256": FRAME_SHA, "model_receipt_sha256": EXACT_MODEL_RECEIPT_SHA,
                            "marvin_bridge_sha256": MARVIN_BRIDGE_SHA, "marvin_config_sha256": file_sha(args.marvin_config),
                            "implementations_sha256": {path.name: file_sha(path) for path in paths},
                            "native_wuji_events_sha256": file_sha(trace_path)}}
    pending = args.out / "manifest.pending"
    write_json(pending, receipt)
    pending.rename(args.out / "manifest.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--docs", type=Path, default=DOCS)
    parser.add_argument("--cxx", default="g++")
    for name in ("cohort", "events", "event-audit", "model", "model-receipt", "frames", "teleop", "bridge",
                 "marvin-config", "wuji", "out"):
        parser.add_argument("--" + name, type=lambda path: Path(path).resolve(), required=True)
    for name in ("hmb-products", "hmb-manifest", "wuji-bridge"):
        parser.add_argument("--" + name, type=lambda path: Path(path).resolve())
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
