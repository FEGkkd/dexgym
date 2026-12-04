"""Independent CPU audit of Cube1 V1-E.1 contact-snapshot evidence.

Inputs are a frozen split manifest, one or more collection directories, and
optionally qualification gradient arrays and their report. No learner is run.
"""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v1e"))
from independent_review import (  # noqa: E402
    LIBRARY, PPO_DIGEST, REFERENCE_DIGEST, digest, pose_rotation_vectors, prediction_evidence, read_json, require,
    state_object_rotation, torch_arrays,
)


HORIZONS = (1, 4, 8)
SPLITS = ("train", "development", "qualification")
FLAGS = ("full", "done", "overflow", "command_infeasible", "numerical_failure")
CHANNELS = ("object_position", "object_rotation")
SMOOTH_CONTACT_RULE = "four branch region signatures agree and loaded hands do not switch from the snapshot"
LEFT = [*range(20), *range(40, 43), *range(46, 49)]
RIGHT = [*range(20, 40), *range(43, 46), *range(49, 52)]
LIMITS = (24, .8, .7)
FORECAST_LIMITS = {1: (2., 2., 2.), 4: (5., 5., 4.), 8: (10., 10., 8.)}
FORECAST_TARGETS = ("object_position_mm", "object_rotation_deg", "keypoint_mm")
CLOCK_DT = .02
PHYSICS_DT = .002
SUPPORT_FLOOR = .02
PULSE = .08
TARGET_SLICES = (slice(104, 107), slice(107, 110))
SUPPORT_COUNTS = ("actuated", "unilateral_actuated", "unilateral_actuated_with_initial_contact",
                  "unilateral_strong_rotation", "unilateral_smooth_strong_rotation")


def canonical_hash(mapping):
    payload = json.dumps(mapping, sort_keys=True, indent=2, allow_nan=False) + "\n"
    return sha256(payload.encode("utf-8")).hexdigest()


def audit_snapshot_receipt(path):
    report = read_json(path)
    require(report["teacher_sha256"] == PPO_DIGEST and report["reference_sha256"] == REFERENCE_DIGEST
            and all(isclose(a, b, abs_tol=1e-6) for a, b in zip(report["gravity"], (0., 0., -9.81), strict=True)),
            "Snapshot repeat has unmatched physical lineage")
    bound = dict(object_position_m=2e-5, object_orientation_rad=2e-4)
    require(report["repeat_budget"] == bound, "Snapshot repeat changed its locked tolerance")

    def audit_branch(data):
        require(bool(data["exact_start"]) and set(data["horizons"]) == {"1", "4", "8"}, "Incomplete repeat witness")
        rows = {}
        for horizon, trace in data["horizons"].items():
            position = max(trace["object_position_error_m"])
            rotation = max(trace["object_orientation_error_rad"])
            regions = all(trace["contact_regions_equal"])
            rows[horizon] = dict(max_position_m=position, max_orientation_rad=rotation, same_contact_regions=regions,
                                 within_repeat_budget=position <= bound["object_position_m"]
                                 and rotation <= bound["object_orientation_rad"] and regions)
        passed = (all(data["exact_start"]) and all(data.get("full_batch_common_state_exact", [True]))
                  and all(data["untouched_lanes_exact"] or []) and all(data["complete_without_terminal"])
                  and all(row["within_repeat_budget"] for row in rows.values()))
        return dict(passed=passed, horizons=rows)

    same = audit_branch(report["same_lane"])
    cross = audit_branch(report["cross_lane"])
    anchor = all(all(report.get(key, [True])) for key in ("anchor_full_batch_common_state_exact", "anchor_exact_start",
                                                         "anchor_complete_without_terminal"))
    passed = anchor and same["passed"] and report["final_batch_restored_exactly"]
    cross_qualified = anchor and same["passed"] and cross["passed"]
    require(report["status"] == ("PASS" if passed else "FAIL")
            and report["cross_lane_qualified_for_fixture"] == cross_qualified, "Snapshot fixture status contradicts its own branch errors")
    return dict(backend=report["backend"], status=report["status"], same_lane=same, cross_lane=cross,
                cross_lane_qualified_for_fixture=cross_qualified, fixture_report_sha256=digest(path),
                compiled_scene_sha256=report["compiled_scene_sha256"],
                scope="Recomputed published repeat gates from the recorded trajectory differences")


def check_manifest(manifest, library):
    require(manifest["schema"] == 1 and manifest["reference_sha256"] == REFERENCE_DIGEST and manifest["reference_states"] == 641,
            "Contact split manifest does not describe the frozen Cube1 clip")
    require(manifest["branch_steps"] == 8 and manifest["physical_horizon"] == 150
            and manifest["epsilon"] == PULSE and manifest["excitation_floor"] == SUPPORT_FLOOR,
            "Contact protocol differs from the frozen physical contract")
    require(manifest["strong_rotation_quotas"] == dict(train=100, development=24, qualification=24),
            "Contact rotation quotas differ")
    registered = manifest["splits"]
    require(set(registered) == set(SPLITS), "An expected physical role is absent")
    ranges = sorted((begin, end, split) for split in SPLITS for begin, end in registered[split]["reference_ranges"])
    require(all(0 <= begin < end <= 640 for begin, end, _ in ranges)
            and all(a[1] <= b[0] for a, b in zip(ranges[:-1], ranges[1:], strict=True)),
            "Registered reference ranges overlap")
    rsi = read_json(library / "rsi_qualification.json")
    eligible = []
    for backend in ("native", "warp"):
        report = rsi[backend]
        require(report["status"] == "PASS" and report["reference_sha256"] == REFERENCE_DIGEST,
                f"{backend} initial-state evidence does not match the clip")
        eligible.append({row["index"] for row in report["rows"] if row["eligible"]})
    shared = eligible[0] & eligible[1]
    historical = manifest.get("anchor_exclusions", {})
    excluded = set(historical.get("frames", []))
    if excluded:
        require(bool(historical.get("source")) and set(historical.get("applies_to", []))
                == {"episode_reset_frame", "sampled_candidate_cursor"}, "Historical anchor exclusion provenance is missing")
    ids = {}
    window = manifest["rollout_steps"] + manifest["branch_steps"]
    require(1 <= manifest["capture_stride"] <= manifest["rollout_steps"] and window < 150,
            "Invalid uninterrupted acquisition and branch window")
    for split in SPLITS:
        row = registered[split]
        base = row["original_episode_id_start"]
        start_frames = row["episode_start_frames"]
        require(len(start_frames) > 0, f"{split} has no original episodes")
        for offset, frame in enumerate(start_frames):
            episode = base + offset
            require(episode not in ids, "Original acquisition episode is registered across roles")
            require(frame in shared and frame not in excluded and frame + 150 < 641
                    and any(begin <= frame and frame + window < end for begin, end in row["reference_ranges"]),
                    f"{split} episode {episode} crosses a physical/reference boundary")
            ids[episode] = (split, frame)
    return ids


def take(path, torch):
    return torch_arrays(torch.load(path, map_location="cpu", weights_only=True))


def exact(left, right, label, np):
    require(np.array_equal(left, right), f"Mismatch in {label}")


def numeric(left, right, label, np, tolerance=2e-6):
    require(np.allclose(left, right, rtol=0., atol=tolerance, equal_nan=True), f"Mismatch in {label}")


def count_clock(elapsed, np):
    complete = np.isfinite(elapsed) & (np.abs(elapsed - CLOCK_DT) <= 2e-5)
    substeps = np.maximum(np.round(np.nan_to_num(elapsed / PHYSICS_DT, nan=0., posinf=0., neginf=0.)), 0)
    return complete, int(substeps.sum())


def active_hands(vector, np):
    return np.stack((np.abs(vector[..., LEFT]).max(-1), np.abs(vector[..., RIGHT]).max(-1)), -1)


def physical_response(trace, np, Rotation):
    endpoints = trace["state"][:, [horizon - 1 for horizon in HORIZONS]]
    rotations = state_object_rotation(endpoints)
    pose_difference = (endpoints[:, :, 2, 116:119] - endpoints[:, :, 3, 116:119],
                       pose_rotation_vectors(rotations[:, :, 3], rotations[:, :, 2], np, Rotation))
    repeat_difference = (endpoints[:, :, 1, 116:119] - endpoints[:, :, 0, 116:119],
                         pose_rotation_vectors(rotations[:, :, 0], rotations[:, :, 1], np, Rotation))
    return pose_difference, repeat_difference


def audit_packet(packet, np, Rotation, *, source=None):
    trace, result = packet["trace"], packet["scores"]
    directions, cases = packet["directions"], len(packet["candidate"]["original_episode_id"])
    require(directions.shape == (cases, 52) and trace["state"].shape == (cases, 8, 4, 134),
            "Branch packet shape differs from the physical protocol")
    axes = packet["direction_id"]
    require(axes.shape == (cases,) and np.all((0 <= axes) & (axes < 60)), "Invalid registered direction index")
    single = axes < 52
    exact(directions[single], np.eye(52)[axes[single]], "physical single-axis directions", np)
    require(np.all(np.count_nonzero(directions[~single], axis=1) >= 2)
            and np.allclose(np.linalg.norm(directions[~single], axis=1), 1., rtol=0., atol=1e-6),
            "Mixed physical directions lack multiple normalized components")
    if source is not None:
        indices = packet["source_snapshot_rows"]
        for name, values in packet["candidate"].items():
            exact(values, source["candidate"][name][indices], f"source candidate {name}", np)
        fields = source["snapshot"]["fields"]
        restored = packet["restored_snapshot"]["fields"]
        require(fields.keys() == restored.keys() == packet["solver_match_fields"].keys(),
                "Snapshot parity does not cover every serialized field")
        actual_matches = []
        for name, values in fields.items():
            expected = np.repeat(values[indices], 4, axis=0)
            actual = restored[name]
            mask = (np.isfinite(expected) & np.isfinite(actual) & (expected == actual)).reshape(cases, 4, -1).all(-1)
            exact(mask, packet["solver_match_fields"][name], f"solver parity/{name}", np)
            actual_matches.append(mask)
        exact(np.stack(actual_matches).all(0), packet["solver_match"], "aggregate solver parity", np)
        numeric(restored["gravity"], np.broadcast_to((0., 0., -9.81), (cases * 4, 3)), "snapshot gravity", np)
        exact(packet["initial"]["observation"].reshape(cases * 4, -1), restored["observation"],
              "physical observation used by branch", np)
        progress = ("cursor", "steps", "position_failure_steps", "rotation_failure_steps")
        history = {"previous_finger_q": "previous_command.finger_q", "previous_wrist_pose": "previous_command.wrist_pose",
                   "previous_wrist_twist": "previous_wrist_twist", "previous_action": "previous_action",
                   "previous_previous_action": "previous_previous_action"}
        for name in progress:
            exact(packet["initial"]["memory"][name].reshape(-1), restored[f"progress.{name}"], f"branch memory/{name}", np)
        for name, field in history.items():
            original = restored[f"history.{field}"]
            exact(packet["initial"]["memory"][name].reshape(original.shape), original, f"branch memory/{name}", np)
    raw = trace["raw_action"]
    scheduled = np.broadcast_to(packet["center_action"][:, None, None], raw.shape).copy()
    scheduled[:, 0, 2] += PULSE * directions
    scheduled[:, 0, 3] -= PULSE * directions
    numeric(raw, scheduled, "central-difference raw action schedule", np, tolerance=1e-7)
    full, substeps = count_clock(trace["elapsed_seconds"], np)
    flags = trace["flags"]
    exact(full, flags[..., 0], "branch full interval clock", np)
    branch_valid = full & ~flags[..., 1:].any(-1)
    valid = np.logical_and.accumulate(branch_valid.all(-1), axis=1)
    contact = trace["contact_fraction"] > 0
    stable_contact = np.logical_and.accumulate((contact == contact[:, :, :1]).all(axis=(2, 3, 4)), axis=1)
    controller = trace["controller_signature"]
    issued = trace["normalized_issued_residual"]
    pos, neg = issued[:, :, 2] - issued[:, :, 0], issued[:, :, 3] - issued[:, :, 0]
    curvature = np.linalg.norm(pos + neg, axis=-1) <= .25 * np.linalg.norm(pos - neg, axis=-1) + 1e-5
    stable_controller = np.logical_and.accumulate((controller == controller[:, :, :1]).all(axis=(2, 3)) & curvature, axis=1)
    expected_hand = active_hands(directions, np) > 0
    out = active_hands(.5 * (pos[:, 0] - neg[:, 0]), np)
    actual_hand = out >= SUPPORT_FLOOR
    excitation = (expected_hand == actual_hand).all(-1) & expected_hand.any(-1)
    good_start = packet["solver_match"].all(-1)
    for name, value in (("continuous_valid", valid), ("stable_controller", stable_controller),
                        ("unchanged_contact_regions", stable_contact), ("expected_hand", expected_hand),
                        ("actual_excited_hand", actual_hand)):
        exact(result[name], value, name, np)
    numeric(result["actual_excitation"], out, "executed hand amplitude", np)
    eligible_frames = packet["candidate"]["reference_cursor"][:, None, None] + np.arange(1, 9)[None, :, None]
    require(np.all((trace["reference_cursor"] == eligible_frames) | ~valid[..., None]),
            "Valid probe interval skips or resets the physical reference cursor")
    displacement, repeat = physical_response(trace, np, Rotation)
    ticks = [h - 1 for h in HORIZONS]
    clean = good_start[:, None] & valid[:, ticks] & excitation[:, None]
    finite_full = np.isfinite(result["plus_minus_state_delta"]).all(-1) & np.isfinite(result["center_repeat_state_delta"]).all(-1)
    geometry = []
    for channel, floor, delta, noise in zip(TARGET_SLICES, (.00005, np.deg2rad(.05)), displacement, repeat, strict=True):
        numeric(result["plus_minus_state_delta"][..., channel], delta, "physical signed pose difference", np)
        numeric(result["center_repeat_state_delta"][..., channel], noise, "physical repeated pose difference", np)
        geometry.append(np.linalg.norm(.5 * delta, axis=-1) >= np.maximum(5 * np.linalg.norm(noise, axis=-1), floor))
    strong = np.stack(geometry, -1) & clean[..., None] & finite_full[..., None]
    smooth = strong & stable_controller[:, ticks, None] & stable_contact[:, ticks, None]
    exact(result["strong_response"], strong, "strong physical response witness", np)
    exact(result["smooth_strong_response"], smooth, "smooth physical response witness", np)
    unilateral = (expected_hand.sum(-1) == 1) & (actual_hand.sum(-1) == 1)
    loaded = (packet["candidate"]["contact_fraction"] > 0).any(-1)
    excited = expected_hand & actual_hand
    response_hand = excited & unilateral[:, None]
    coverage = np.stack((excited.sum(0), response_hand.sum(0), (response_hand & loaded).sum(0),
                         (response_hand & strong[..., 1].any(-1, keepdims=True)).sum(0),
                         (response_hand & smooth[..., 1].any(-1, keepdims=True)).sum(0)))
    return dict(full=int(full.sum()), substeps=substeps, cases=cases, strong=strong, smooth=smooth,
                coverage=coverage, h4_unilateral_rotation=(response_hand & smooth[:, 1, 1, None]).sum(0),
                h4_actuating_hand_loaded=(response_hand & loaded & smooth[:, 1, 1, None]).sum(0),
                h4_both_loaded=(response_hand & loaded.all(-1, keepdims=True) & smooth[:, 1, 1, None]).sum(0),
                eligible=good_start[:, None] & excitation[:, None] & valid & stable_controller & stable_contact,
                physical_valid=valid,
                displacement=displacement, repeat=repeat, initial=packet["initial"], trace=trace)


def validate_cost(receipt, attempted, raw_full, raw_substeps, recorded_controls):
    require(receipt["attempted_controls"] == attempted, "Incorrect billed packet width")
    padding = attempted - recorded_controls
    require(0 <= padding and raw_full <= receipt["completed_controls"] <= raw_full + padding
            and raw_substeps <= receipt["physical_solver_substeps"] <= raw_substeps + 10 * padding,
            "Packet cost contradicts the measured clocks or maximum padding")


def acquisition_lane_order(trace, worlds, steps):
    """Normalize time-major original acquisition packets to lane × tick in memory."""
    dimensions = trace["elapsed_seconds"].shape
    require(dimensions in ((steps, worlds), (worlds, steps)),
            f"Acquisition clock has shape {dimensions}; registration expects {worlds} worlds × {steps} ticks")
    require(all(array.ndim >= 2 and array.shape[:2] == dimensions for array in trace.values()),
            "Acquisition tensors disagree on their world and tick axes")
    if worlds != steps and dimensions == (steps, worlds):
        return {name: array.swapaxes(0, 1) for name, array in trace.items()}, "tick_world"
    return trace, "world_tick"


def audit_collection(directory, manifest, registered, torch, np, Rotation):
    registration = read_json(directory / "registration.json")
    report = read_json(directory / "collection_report.json")
    role = registration["split"]
    require(role in SPLITS and report["split"] == role
            and registration["split_manifest_sha256"] == report["manifest_sha256"] == canonical_hash(manifest),
            "Collection role or manifest identity differs")
    require(tuple(registration["physical_flags"]) == FLAGS and tuple(registration["horizon_order"]) == HORIZONS
            and tuple(registration["lane_order"]) == ("center", "repeat", "plus", "minus")
            and registration["epsilon"] == PULSE and not registration["independent_qualified"]
            and not report["passes_action_gradient_gate"], "Collection was incorrectly promoted into qualification")
    campaign_path = directory / "campaign_manifest.json"
    campaign = read_json(campaign_path) if campaign_path.is_file() else {}
    if campaign:
        scene = campaign["scene_identity"]
        require(scene["reference_sha256"] == REFERENCE_DIGEST and scene["teacher_sha256"] == PPO_DIGEST
                and campaign["contact_manifest_sha256"] == canonical_hash(manifest),
                "Collection campaign provenance does not match the frozen task and manifest")
    budget, prior = registration["budget"], registration["earlier_attempted_controls"]
    require(0 < budget <= 300_000 and prior + budget <= 300_000
            and (registration["extension"] and role == "train" and prior > 0 or not registration["extension"]
                 and prior == 0 and budget <= 100_000), "Collection budget or extension is out of protocol")
    n, rounds = registration["num_envs"], registration["registered_acquisition_rounds"]
    offset = registration["episode_offset"]
    base = manifest["splits"][role]["original_episode_id_start"]
    width = manifest["rollout_steps"]
    expected = (base + offset, base + offset + rounds * n)
    acquisition, acquisition_total = {}, np.zeros(3, dtype=np.int64)
    acquisition_layouts = {}
    capture_files = sorted(directory.glob("acquisition-*-snapshot.pt"))
    expected_captures = set()
    historical = manifest.get("anchor_exclusions", {}).get("frames", [])
    for batch in range(rounds):
        stem = f"acquisition-{batch:03d}"
        raw = take(directory / f"{stem}.pt", torch)
        raw["trace"], acquisition_layouts[f"{stem}.pt"] = acquisition_lane_order(raw["trace"], n, width)
        ids, frames = raw["original_episode_id"], raw["reset_frame"]
        exact(ids, np.arange(expected[0] + batch * n, expected[0] + (batch + 1) * n), "acquisition episode IDs", np)
        exact(frames, np.asarray([registered[int(e)][1] for e in ids]), "reset frame registry", np)
        require(all(registered[int(e)][0] == role for e in ids), "Acquisition crossed its frozen split")
        behavior = ((ids - base) // len(manifest["splits"][role]["reference_ranges"]) % 2).astype(bool)
        exact(raw["is_structured"], behavior, "registered acquisition behavior", np)
        acquisition[stem] = raw
        elapsed = raw["trace"]["elapsed_seconds"]
        full, substeps = count_clock(elapsed, np)
        exact(full, raw["trace"]["flags"][..., 0], "acquisition full-step flags", np)
        alive = np.logical_and.accumulate(full & ~raw["trace"]["flags"][..., 1:].any(-1), axis=1)
        exact(alive, raw["trace"]["alive"], "acquisition preterminal mask", np)
        receipt = read_json(directory / f"{stem}.json")
        validate_cost(receipt, n * width, int(full.sum()), substeps, elapsed.size)
        loaded = (raw["trace"]["contact_fraction"] > 0).any(axis=(2, 3))
        captures = {f"{stem}-{tick:03d}-snapshot.pt" for tick in range(manifest["capture_stride"], width + 1,
                                                                    manifest["capture_stride"])
                    if (alive[:, tick - 1] & loaded[:, tick - 1] & ~np.isin(frames + tick, historical)).any()}
        require(len(captures) == receipt["snapshot_groups"], "Acquisition receipt omitted a declared contact capture")
        expected_captures.update(captures)
        acquisition_total += (receipt["attempted_controls"], receipt["completed_controls"], receipt["physical_solver_substeps"])
    require(expected_captures == {path.name for path in capture_files}, "Saved anchor groups differ from the physical acquisition trace")

    @lru_cache(maxsize=2)
    def source_capture(snapshot_id):
        parent, stamp = snapshot_id.rsplit("-", 1)
        tick = int(stamp)
        require(tick % manifest["capture_stride"] == 0 and 0 < tick <= width, "Unregistered acquisition capture tick")
        original = acquisition[parent]
        source = take(directory / f"{snapshot_id}-snapshot.pt", torch)
        raw = source["candidate"]
        worlds = raw["source_world"]
        loaded = (original["trace"]["contact_fraction"][:, tick - 1] > 0).any(axis=(1, 2))
        excluded = manifest.get("anchor_exclusions", {}).get("frames", [])
        advertised = original["trace"]["alive"][:, tick - 1] & loaded & ~np.isin(original["reset_frame"] + tick, excluded)
        exact(worlds, np.flatnonzero(advertised), "complete predeclared contact anchor capture", np)
        require(np.all(original["trace"]["alive"][worlds, tick - 1]), "Contact snapshot acquired after a terminal")
        exact(raw["original_episode_id"], original["original_episode_id"][worlds], "snapshot acquisition episode", np)
        exact(raw["reset_frame"], original["reset_frame"][worlds], "snapshot reset frame", np)
        exact(raw["reference_cursor"], raw["reset_frame"] + tick, "snapshot reference progress", np)
        exact(raw["contact_fraction"], original["trace"]["contact_fraction"][worlds, tick - 1], "snapshot loaded contacts", np)
        require(np.all((raw["contact_fraction"] > 0).any(axis=(1, 2))), "Snapshot was not captured during measured contact")
        return source

    candidate_counts = 0
    for path in capture_files:
        record = source_capture(path.stem.removesuffix("-snapshot"))
        candidate_counts += len(record["candidate"]["source_world"])
    totals, support = acquisition_total.copy(), np.zeros((len(SUPPORT_COUNTS), 2), dtype=np.int64)
    strong_counts, smooth_counts = np.zeros((3, 2), dtype=np.int64), np.zeros((3, 2), dtype=np.int64)
    h4 = np.zeros((3, 2), dtype=np.int64)
    keys, compact = set(), []
    training_path = directory / "pairs.pt"
    training = take(training_path, torch) if training_path.is_file() else None
    require(training is None or role == "train", "A held-out role exported training pairs")
    pair_offset = 0
    packets = sorted(directory.glob("branches-*.pt"))
    for path in packets:
        receipt = read_json(path.with_suffix(".json"))
        packet = take(path, torch)
        got = audit_packet(packet, np, Rotation, source=source_capture(receipt["source_snapshot_id"]))
        validate_cost(receipt, n * 8, got["full"], got["substeps"], got["cases"] * 8 * 4)
        totals += (receipt["attempted_controls"], receipt["completed_controls"], receipt["physical_solver_substeps"])
        support += got["coverage"]
        strong_counts += got["strong"].sum(0)
        smooth_counts += got["smooth"].sum(0)
        h4 += (got["h4_unilateral_rotation"], got["h4_actuating_hand_loaded"], got["h4_both_loaded"])
        candidate = packet["candidate"]
        for episode, cursor, axis in zip(candidate["original_episode_id"], candidate["reference_cursor"], packet["direction_id"], strict=True):
            key = (int(episode), int(cursor), int(axis))
            require(key not in keys and expected[0] <= key[0] < expected[1], "Duplicated or cross-split physical finite difference")
            keys.add(key)
        from_branch = got["smooth"].any(axis=(1, 2))
        rows = int(from_branch.sum())
        if training is not None:
            values = dict(x0=got["initial"]["state"][from_branch, 0], auxiliary=got["initial"]["auxiliary"][from_branch, 0],
                          commands=got["trace"]["issued_command"][from_branch, :, 2:],
                          state_delta=packet["scores"]["plus_minus_state_delta"][from_branch],
                          strong=got["smooth"][from_branch])
            for name, array in values.items():
                exact(training[name][pair_offset:pair_offset + rows], array, f"training provenance/{name}", np)
        pair_offset += rows
        compact.append(dict(episode=candidate["original_episode_id"], cursor=candidate["reference_cursor"],
                            direction=packet["direction_id"], eligible=got["eligible"], physical_valid=got["physical_valid"],
                            displacement=got["displacement"], repeat=got["repeat"],
                            center_state=got["initial"]["state"][:, 0], initial_contact=candidate["contact_fraction"],
                            center_contact=got["trace"]["contact_fraction"][:, :, 0],
                            center_flags=got["trace"]["flags"][:, :, 0],
                            center_commands=got["trace"]["issued_command"][:, :, 0],
                            center_endpoints=got["trace"]["state"][:, [h - 1 for h in HORIZONS], 0]))
    audit_path = directory / "same-world-audit.pt"
    if audit_path.is_file():
        witness = read_json(audit_path.with_suffix(".json"))
        require(not witness["used_for_training"], "Same-world negative control entered the fitted pair set")
        audit = audit_packet(take(audit_path, torch), np, Rotation)
        audit_cost = dict(attempted_controls=witness["attempted_physical_controls"],
                          completed_controls=witness["completed_physical_controls"],
                          physical_solver_substeps=witness["physical_solver_substeps"])
        validate_cost(audit_cost, 4 * n * 8, audit["full"], audit["substeps"], audit["cases"] * 8 * 4)
        totals += tuple(audit_cost.values())
    require(totals.tolist() == [report["attempted_controls"], report["completed_controls"], report["physical_solver_substeps"]]
            and totals[0] <= budget and prior + totals[0] == report["cumulative_attempted_controls"],
            "Collection total diverges from clock-qualified packet receipts")
    require(report["same_world_audit"] == audit_path.is_file()
            and report["source_candidate_states"] == candidate_counts and report["original_episode_end_offset"] == offset + rounds * n
            and report["acquisition_attempted_controls"] == acquisition_total[0]
            and report["probe_packets"] == len(packets) and report["matched_probe_cases"] == len(keys)
            and report["smooth_pair_rows"] == pair_offset,
            "Collection count differs from actual raw arrays")
    if role == "train":
        require((training is not None) == (pair_offset > 0), "Training export presence contradicts admitted pair count")
        if training is not None:
            require(all(len(value) == pair_offset for value in training.values()), "Training export has untraced rows")
    require(report["support_by_hand"] == dict(zip(SUPPORT_COUNTS, support.tolist(), strict=True))
            and report["strong_by_horizon_and_channel"] == strong_counts.tolist()
            and report["smooth_by_horizon_and_channel"] == smooth_counts.tolist(), "Contact support tallies differ")
    quota = manifest["strong_rotation_quotas"][role]
    require(report["strong_rotation_per_hand_quota"] == quota
            and report["strong_rotation_quota_met"] == (support[3] >= quota).tolist()
            and report["smooth_rotation_quota_met"] == (support[4] >= quota).tolist(), "Rotation quota receipt disagrees")
    public = dict(split=role, original_episode_range=list(expected), attempted=int(totals[0]), completed=int(totals[1]),
                  physical_solver_substeps=int(totals[2]), candidate_snapshots=candidate_counts,
                  matched_probe_cases=len(keys), training_pair_rows=pair_offset if role == "train" else 0,
                  h4_unilateral_rotation=h4[0].tolist(), h4_actuating_hand_loaded=h4[1].tolist(),
                  h4_both_hands_loaded_during_anchor_interval=h4[2].tolist(),
                  report_sha256=digest(directory / "collection_report.json"),
                  source_acquisition_tensor_layouts=acquisition_layouts,
                  diagnostic_only=campaign.get("diagnostic_only"),
                  snapshot_receipt_sha256=campaign.get("snapshot_receipt_sha256"),
                  limitations=["Filler-lane solver clocks are bounded by packet receipts because only probe lanes are saved",
                               "Loaded fractions do not resolve simultaneous substep loads or directional support force"])
    return public, compact, registration, report


def metric(gradient, physical, noise, accepted, epsilon, floor, np):
    strong = accepted & (epsilon * np.linalg.norm(physical, axis=-1) >= np.maximum(5 * np.linalg.norm(noise, axis=-1), floor))
    finite = np.isfinite(gradient).all(-1)
    compared = strong & finite
    a, b = gradient[compared], physical[compared]
    chosen = np.arange(len(a)), np.argmax(np.abs(b), axis=-1)
    cosine = (a * b).sum(-1) / (np.maximum(np.linalg.norm(a, axis=-1), 1e-8)
                                * np.maximum(np.linalg.norm(b, axis=-1), 1e-8))
    return dict(eligible=int(accepted.sum()), strong_response=int(strong.sum()), compared=int(compared.sum()),
                nonfinite_model_response=int((strong & ~finite).sum()),
                direction_agreement=float((np.sign(a[chosen]) == np.sign(b[chosen])).mean()) if len(a) else None,
                cosine_median=float(np.median(cosine)) if len(a) else None)


def qualify(row):
    count, agreement, cosine = LIMITS
    return (row["compared"] >= count and not row["nonfinite_model_response"]
            and row["direction_agreement"] >= agreement and row["cosine_median"] >= cosine)


def audit_gradient(report, raw, pieces, np):
    require(bool(pieces), "Gradient qualification requires raw packets from one qualification collection")
    fields = ("episode", "cursor", "direction", "eligible", "physical_valid", "initial_contact", "center_contact")
    combined = {name: np.concatenate([piece[name] for piece in pieces]) for name in fields}
    for raw_name, packet_name in zip(("episode", "reference_cursor", "direction_id"), fields[:3], strict=True):
        exact(raw[raw_name], combined[packet_name], "gradient-to-packet row binding", np)
    epsilon = raw["epsilon"]
    numeric(epsilon, np.full_like(epsilon, PULSE), "gradient perturbation amplitude", np, tolerance=1e-7)
    axes = combined["direction"]
    initial_hands = (combined["initial_contact"] > 0).any(-1)
    center_hands = (combined["center_contact"] > 0).any(-1)
    temporal_stable = np.logical_and.accumulate((center_hands == initial_hands[:, None]).all(-1), axis=1)
    left = np.isin(axes, LEFT)
    right = np.isin(axes, RIGHT)
    selections = {"all": np.ones_like(left), "left": left, "right": right}
    rows = {}
    centers = raw["initial_issued_abs_error"]
    parity = np.isfinite(centers) & (centers <= 2e-5)
    require(report["protocol"]["primary_horizon"] == 4
            and (report["protocol"]["min_strong_responses"], report["protocol"]["direction_agreement"],
                 report["protocol"]["cosine_median"]) == LIMITS
            and report["protocol"].get("smooth_contact_rule") == SMOOTH_CONTACT_RULE,
            "Reported action gradient qualification changed its primary horizon, contact rule or thresholds")
    require((report["first_step_issued_command_parity"]["matched"], report["first_step_issued_command_parity"]["total"])
            == (int(parity.sum()), len(parity)), "Recorded actuator parity count disagrees with its raw errors")
    for i, horizon in enumerate(HORIZONS):
        key = str(horizon)
        lawful = combined["eligible"][:, horizon - 1] & temporal_stable[:, horizon - 1] & parity
        claimed = raw["horizons"][key]["eligible"]
        escapes = int((claimed & ~lawful).sum())
        require(escapes == 0, f"{horizon}-step gradient gate admitted {escapes} nonqualified physical branch rows")
        require(np.array_equal(lawful, claimed), f"{horizon}-step independently qualified rows were censored")
        receipt = report["horizons"][key]
        require(receipt["eligible"] == int(lawful.sum()) and receipt["attempted_cases"] == len(lawful)
                and receipt["eligible_episodes"] == len(np.unique(combined["episode"][lawful]))
                and receipt["valid_physics"] == int(combined["physical_valid"][:, horizon - 1].sum())
                and receipt["temporal_loaded_hand_switch"]
                == int((combined["physical_valid"][:, horizon - 1] & ~temporal_stable[:, horizon - 1]).sum()),
                f"{horizon}-step receipt misstates independent physical denominators")
        support = {}
        for group, selection in selections.items():
            support[group] = {}
            for j, (channel, floor) in enumerate(zip(CHANNELS, (.00005, np.deg2rad(.05)), strict=True)):
                truth = np.concatenate([piece["displacement"][j][:, i] for piece in pieces]) / (2 * epsilon[:, None])
                noise = np.concatenate([piece["repeat"][j][:, i] for piece in pieces])
                numeric(raw["horizons"][key]["truth"][channel], truth, "gradient ground truth", np, tolerance=3e-5)
                numeric(raw["horizons"][key]["noise"][channel], noise, "gradient repeat noise", np)
                if group == "all":
                    physical_support = epsilon * np.linalg.norm(truth, axis=-1)
                    strong = lawful & (physical_support >= np.maximum(5 * np.linalg.norm(noise, axis=-1), floor))
                    exact(raw["horizons"][key]["strong"][channel], strong, "qualified strong response witness", np)
                row = metric(raw["raw_action_jvp"][channel][i], truth, noise, lawful & selection, epsilon, floor, np)
                reported = report["horizons"][key]["groups"][group][channel]
                for name, value in row.items():
                    other = reported[name]
                    require((value == other if value is None or other is None else isclose(value, other, abs_tol=2e-4)),
                            f"{horizon}-step {group}/{channel}/{name} differs")
                support[group][channel] = row
        passed = all(qualify(row) for group in support.values() for row in group.values())
        require(passed == report["horizons"][key]["pass"], "Gradient gate contradicts recomputation")
        rows[key] = dict(passed=passed, support=support, eligible=int(lawful.sum()))
    return rows


def audit_forecast(report, pieces, np, *, raw=None, rotation=None):
    fields = ("episode", "cursor", "center_state", "initial_contact", "center_contact", "center_flags")
    if raw is not None:
        fields += ("center_commands", "center_endpoints")
    value = {name: np.concatenate([piece[name] for piece in pieces]) for name in fields}
    _, first = np.unique(np.stack((value["episode"], value["cursor"]), axis=1), axis=0, return_index=True)
    first.sort()
    require(report["distinct_episode_cursor_pairs"] == len(first)
            and report["distinct_episodes"] == len(np.unique(value["episode"][first])),
            "Forecast independently held-out cohort counts differ")
    start = value["center_state"][first]
    contact = (value["initial_contact"][first] > 0).any(-1)
    center = (value["center_contact"][first] > 0).any(-1)
    flags = value["center_flags"][first]
    valid = np.logical_and.accumulate(flags[..., 0] & ~flags[..., 1:].any(-1), axis=1)
    moving_linear = np.linalg.norm(start[:, 128:131], axis=-1) >= .03
    moving_angular = np.linalg.norm(start[:, 131:134], axis=-1) >= .4
    moving = moving_linear | moving_angular
    rows = {}
    steps = {}
    if raw is not None:
        for name, field in (("episode", "episode"), ("reference_cursor", "cursor"), ("input", "center_state"),
                            ("commands", "center_commands")):
            exact(raw[name], value[field][first], f"forecast branch binding/{name}", np)
    for index, horizon in enumerate(HORIZONS):
        key = str(horizon)
        receipt = report["horizons"][key]
        masks = dict(all=np.ones(len(first), dtype=bool), static_hold=~moving & contact.any(-1), dynamic=moving,
                     dynamic_rotation=moving_angular, initially_no_contact=~contact.any(-1),
                     initially_left_only=contact[:, 0] & ~contact[:, 1], initially_right_only=contact[:, 1] & ~contact[:, 0],
                     initially_both=contact.all(-1),
                     center_contact_switch=(center[:, :horizon] != contact[:, None]).any(axis=(1, 2)))
        counts = {label: int((present & valid[:, horizon - 1]).sum()) for label, present in masks.items()}
        if raw is not None:
            saved = raw["horizons"][key]
            exact(saved["states"]["measured"], value["center_endpoints"][first, index], "forecast ground truth branch", np)
            for label, mask in masks.items():
                exact(saved["groups"][label], mask & valid[:, horizon - 1], f"forecast subgroup membership/{label}", np)
            steps[key] = saved["states"] | {"groups": saved["groups"]}
        require(counts == receipt["denominators"], f"{horizon}-step forecast group denominators differ from source contacts")
        thresholds = dict(zip(FORECAST_TARGETS, FORECAST_LIMITS[horizon], strict=True))
        require(receipt["thresholds"] == thresholds, "Forecast thresholds changed")
        for variant, groups in receipt["predictors"].items():
            for name, count in counts.items():
                for target in thresholds:
                    metric_row = groups[name][target]
                    require(0 <= metric_row["count"] <= count and metric_row["nonfinite"] == count - metric_row["count"]
                            and (metric_row["p95"] is None) == (metric_row["count"] == 0),
                            f"{horizon}/{variant}/{name}/{target} has inconsistent forecast evidence")
        model = receipt["predictors"]["world_model"]["all"]
        passed = all(model[target]["p95"] is not None and model[target]["p95"] <= limit
                     and model[target]["nonfinite"] == 0 for target, limit in thresholds.items())
        require(receipt["pass"] == passed, "Reported forecast gate differs from its registered thresholds")
        rows[key] = dict(passed=passed, denominators=counts, model_p95={name: model[name]["p95"] for name in thresholds})
    if raw is None:
        return dict(horizons=rows, limitation="Forecast model arrays were not provided; saved P95 values are runner-reported")
    checked = prediction_evidence({"input": raw["input"], "episode_id": raw["episode"],
                                   "reference_cursor": raw["reference_cursor"], "steps": steps},
                                  report | {"requested_windows": len(first), "distinct_episode_ids": report["distinct_episodes"]},
                                  np, rotation)
    for key, row in checked.items():
        require(row["passed"] == rows[key]["passed"], "Independent forecast P95 changed the recorded gate")
        rows[key]["model_p95"] = {name: row["predictors"]["world_model"]["all"][name]["p95"] for name in FORECAST_TARGETS}
    return dict(horizons=rows, verification="Bound saved arrays to actual nominal branches and recomputed P95 with Native geometry")


def audit_usefulness(directory, collection, manifest, torch, np):
    report_path = directory / "contact_usefulness_report.json"
    register_path = directory / "contact_usefulness_registration.json"
    raw_path = directory / "contact_usefulness_raw.pt"
    report, register = read_json(report_path), read_json(register_path)
    raw = take(raw_path, torch)
    require(raw["report"] == report and not report["learning_performed"], "Reward-only receipt was changed or claims a policy update")
    require(register["split"] == report["split"] == "qualification"
            and register["split_manifest_sha256"] == report["split_manifest_sha256"] == canonical_hash(manifest)
            and register["collection_receipt_sha256"] == digest(collection / "collection_report.json")
            and report["usefulness_registration_sha256"] == digest(register_path), "Usefulness test declared the wrong holdout")
    require(register["horizon_control_intervals"] == report["horizon_control_intervals"] == 4
            and register["raw_action_pulse_l2"] == report["raw_action_pulse_l2"] == .05,
            "Usefulness test changed the frozen horizon or perturbation")
    exact_thresholds = dict(min_distinct_source_cases=24, median_ascent_minus_center_strictly_positive=True,
                            min_win_fraction_for_each_comparison=.55,
                            comparison_margin="measured absolute same-action return replicate difference",
                            minimum_issued_gradient_cases_per_hand_channel=4)
    require(report["thresholds"] == register["thresholds"] == exact_thresholds,
            "Useful-action thresholds changed")
    for name, hashed in register["snapshot_sha256"].items():
        require(Path(name).name == name and digest(collection / name) == hashed, "Usefulness source snapshot differs")
    @lru_cache(maxsize=2)
    def source_anchor(name):
        return take(collection / name, torch)["candidate"]

    for item in register["selected"]:
        require(item["path"] in register["snapshot_sha256"], "Usefulness row has no source snapshot checksum")
        witness = source_anchor(item["path"])
        index = item["row"]
        for name in ("original_episode_id", "reference_cursor", "reset_frame", "acquisition_control", "source_world"):
            require(item[name] == int(witness[name][index]), f"Usefulness source anchor misstates {name}")
        require(item["loaded_hands"] == (witness["contact_fraction"][index] > 0).any(axis=-1).tolist(),
                "Usefulness source anchor misstates loaded hands")
    registered_ops = {row["original_episode_id"] for row in register["selected"]}
    require(len(registered_ops) == len(register["selected"]) == report["attempted_distinct_source_episodes"],
            "Usefulness repeated an original held-out episode")
    arms = ("center", "ascent", "descent", "random", "repeat_center")
    valid_cases, all_deltas, command_path, repeat_cases, row_cases = [], [], [], [], []
    comparison_margins = []
    viable_total = 0
    issued_groups = {"left_fingers": (list(range(20)), list(range(20))),
                     "right_fingers": (list(range(20, 40)), list(range(20, 40))),
                     "left_wrist": ([40, 41, 42, *range(46, 55)], [40, 41, 42, 46, 47, 48]),
                     "right_wrist": ([43, 44, 45, *range(55, 64)], [43, 44, 45, 49, 50, 51])}
    gradient_groups = dict.fromkeys(issued_groups, 0)
    raw_full = raw_substeps = 0
    gamma = report["gamma"]
    require(gamma == register["gamma"] and 0 < gamma <= 1., "Usefulness discount changed")
    for piece in raw["rows"]:
        piece = torch_arrays(piece)
        cases = piece["cases"]
        row_cases.extend(cases)
        model = piece["model"]
        tape = piece["raw_center_tape"]
        discounts = np.asarray([gamma**tick for tick in range(4)], dtype=tape.dtype)
        direction = model["ascent_direction"]
        random = piece["random_direction"]
        require(tape.shape == (len(cases), 4, 52) and np.allclose(np.linalg.norm(random, axis=-1), 1., atol=1e-6),
                "Usefulness comparison did not preserve its action space and random-pulse normalization")
        counts, totals = {}, {}
        for arm, sign, vector in zip(arms, (0., 1., -1., 1., 0.), (direction, direction, direction, random, direction), strict=True):
            branch = piece["raw_branches"][arm]
            numeric(branch["raw_action"][:, 0] - tape[:, 0], sign * .05 * vector, f"{arm} raw pulse", np)
            exact(branch["raw_action"][:, 1:], tape[:, 1:], f"{arm} frozen future actions", np)
            full, substeps = count_clock(branch["physical_time_s"], np)
            raw_full += int(full.sum())
            raw_substeps += substeps
            exact(full, branch["flags"][..., 0], f"{arm} measured full intervals", np)
            restored = np.stack(tuple(branch["exact_snapshot_fields"].values())).all(axis=0)
            exact(restored, branch["exact_restored"], f"{arm} aggregate snapshot parity", np)
            valid = np.logical_and.accumulate(full & ~branch["flags"][..., 1:].any(-1)
                                              & np.isfinite(branch["reward"]), axis=1) & restored[:, None]
            exact(valid, branch["active"], f"{arm} physical return prefix", np)
            exact(valid[:, -1], branch["valid"], f"{arm} complete return mask", np)
            counts[arm] = valid[:, -1]
            totals[arm] = (branch["reward"] * discounts[None]).sum(-1)
            numeric(totals[arm], branch["r0_return"], f"{arm} discounted R0", np)
        valid = np.asarray(model["finite_valid_direction"], dtype=bool) & np.stack([counts[arm] for arm in arms[:4]]).all(0)
        exact(valid, piece["metrics"]["valid"], "reserved anchor usefulness gate mask", np)
        repeat_valid = counts["repeat_center"] & counts["center"]
        exact(repeat_valid, piece["metrics"]["repeat_valid"], "physical repeat-center validity", np)
        valid &= repeat_valid
        valid_cases.extend(valid.tolist())
        conditional = np.stack([totals["ascent"] - totals[arm] for arm in ("center", "descent", "random")], axis=1)
        all_deltas.append(conditional[valid])
        repeat_difference = np.abs(totals["repeat_center"] - totals["center"])
        comparison_margins.append(repeat_difference[valid])
        repeat_cases.extend(repeat_difference[repeat_valid].tolist())
        physical_excitation = np.linalg.norm(piece["raw_branches"]["ascent"]["issued"][:, 0]
                                             - piece["raw_branches"]["descent"]["issued"][:, 0], axis=-1) > 1e-6
        command_path.extend((valid & physical_excitation & (model["actor_parameter_gradient_norm"] > 0)
                             & (np.linalg.norm(model["issued_command_jvp"], axis=-1) > 0)).tolist())
        command = model["issued_command_jvp"]
        via_issued = model["raw_gradient_through_issued"]
        viable = (valid & (model["actor_parameter_gradient_norm"] > 1e-10)
                  & np.isfinite(command).all(-1) & np.isfinite(via_issued).all(-1))
        viable_total += int(viable.sum())
        for name, (issued_indices, raw_indices) in issued_groups.items():
            issued = np.linalg.norm(command[:, issued_indices], axis=-1) > 1e-8
            linked = np.linalg.norm(via_issued[:, raw_indices], axis=-1) > 1e-10
            gradient_groups[name] += int((viable & issued & linked).sum())
    require(row_cases == register["selected"], "Usefulness arm replay changed evaluated source episode order")
    deltas = np.concatenate(all_deltas)
    margins = np.concatenate(comparison_margins)
    median = float(np.median(deltas[:, 0])) if len(deltas) else None
    wins = (deltas > margins[:, None]).sum(axis=0).tolist()
    fractions = [count / len(deltas) if len(deltas) else None for count in wins]
    passed = len(deltas) >= 24 and median > 0 and min(fractions) >= .55
    recorded = report["r0_four_step_gate"]
    require(recorded["wins_exceed_absolute_same_action_repeat_difference"] is True
            and len(deltas) == recorded["valid_distinct_source_cases"] == sum(valid_cases)
            and passed == recorded["passed"] and report["status"] == ("PASS" if passed else "FAIL")
            and wins == [recorded["ascent_win_counts"][arm] for arm in ("center", "descent", "random")],
            "Reward gate differs from the actual four-step physical comparisons")
    require((median is None and recorded["median_ascent_minus_center"] is None)
            or (median is not None and isclose(median, recorded["median_ascent_minus_center"], abs_tol=2e-6)),
            "Reported ascent gain differs from discounted physical returns")
    for arm, fraction in zip(("center", "descent", "random"), fractions, strict=True):
        require(fraction == recorded[f"ascent_greater_than_{arm}_fraction"], f"{arm} comparator denominator changed")
    gradient_pass = viable_total >= 24 and all(total >= 4 for total in gradient_groups.values())
    require(report["reward_usefulness_pass"] == passed and report["actor_command_gradient_pass"] == gradient_pass
            and report["gradient_path"]["viable_actor_cases"] == viable_total
            and {name: values["nonzero_issued_jvp_and_raw_gradient_cases"] for name, values
                 in report["gradient_path"]["groups"].items()} == gradient_groups,
            "Actor gradient report differs from correctly separated issued/Actor-path groups")
    cost = report["physical_cost"]
    represented = len(row_cases) * len(arms) * 4
    padding = cost["attempted_control_intervals"] - represented
    require(0 <= padding and raw_full <= cost["completed_control_intervals"] <= raw_full + padding
            and raw_substeps <= cost["solver_substeps"] <= raw_substeps + padding * 10
            and cost["attempted_control_intervals"] <= register["physical_budget_control_intervals"],
            "Usefulness budget contradicts recorded control intervals")
    bootstrap = report["bootstrap_diagnostic"]
    require(bootstrap is None or bootstrap["gate_credit"] is False, "Critic diagnostic was promoted into the no-bootstrap reward gate")
    return dict(passed=passed, actor_command_gradient_pass=gradient_pass, viable_actor_cases=viable_total,
                actor_command_group_counts=gradient_groups, valid_distinct_source_cases=len(deltas), median_ascent_minus_center=median,
                win_counts=dict(zip(("center", "descent", "random"), wins, strict=True)),
                nonzero_command_and_actor_path_cases=sum(command_path),
                center_repeat_p95=float(np.percentile(repeat_cases, 95)) if repeat_cases else None,
                source_sha256={path.name: digest(path) for path in (report_path, register_path, raw_path)})


def audit_decision(directory, forecast, gradient, selection, usefulness=None):
    path = directory / "qualification_gate.json"
    gate = read_json(path)
    require(gate["primary_horizon"] == 4, "Actor authorization did not use the frozen four-step horizon")
    used = read_json(directory / "campaign_manifest.json")
    require(gate["checkpoint_sha256"] == used["source_wm_sha256"], "Qualification manifest names a different checkpoint")
    if selection is not None:
        selected = read_json(selection)
        require(gate["checkpoint_sha256"] == selected["checkpoint_sha256"], "Gate used a different arm from the development selection")
        require(all(selected[name] == 0 for name in ("actor_updates", "critic_updates", "imagined_transitions")),
                "WM candidate selection was contaminated with actor or critic training")
    require(gate["prediction_pass"] == forecast["horizons"]["4"]["passed"]
            and gate["action_gradient_pass"] == gradient["4"]["passed"],
            "Actor authorization contradicts the frozen forecast or both-hand gradient gate")
    reward = gate["usefulness"]
    for name in ("reward_usefulness_pass", "actor_command_gradient_pass"):
        require(gate[name] == (bool(reward[name]) if isinstance(reward, dict) else False),
                "Actor authorization contradicts its usefulness receipt")
    if usefulness is not None:
        require(gate["reward_usefulness_pass"] == usefulness["passed"], "Actor authorization contradicts independent physical reward arithmetic")
        require(gate["actor_command_gradient_pass"] == usefulness["actor_command_gradient_pass"],
                "Actor command-gradient gate contradicts independently grouped command-path arrays")
    expected = all(gate[key] for key in ("prediction_pass", "action_gradient_pass",
                                          "reward_usefulness_pass", "actor_command_gradient_pass"))
    require(gate["arm_qualification"] == expected, "Actor authorization bypassed a required four-step gate")
    require(not gate.get("formal_actor_training", False), "Qualification reports optimizer activity that this stage does not perform")
    if "formal_actor_training_authorized" in gate:
        require(gate["formal_actor_training_authorized"] == expected, "Actor authorization flag contradicts the evidence conjunction")
    return dict(reported_authorized=expected, sha256=digest(path), manifest_sha256=digest(directory / "campaign_manifest.json"),
                scope="Gate conjunction checked; model gradients remain trainer-exported evidence.", reward_audit=usefulness)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--collection", type=Path, action="append")
    parser.add_argument("--snapshot-receipt", type=Path, action="append", default=[])
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--gradient-report", type=Path)
    parser.add_argument("--gradient-evidence", type=Path)
    parser.add_argument("--historical-qualification", type=Path)
    parser.add_argument("--qualification-dir", type=Path)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    require(bool(args.gradient_report) == bool(args.gradient_evidence), "Provide both gradient receipt and gradient tensors")
    require(not (args.qualification_dir and args.gradient_report), "Supply either a qualification directory or standalone gradient files")
    snapshots = [audit_snapshot_receipt(path) for path in args.snapshot_receipt]
    if not args.manifest and not args.collection and snapshots:
        require(not (args.qualification_dir or args.gradient_report or args.selection or args.historical_qualification),
                "Collection inputs are required to audit qualification evidence")
        print(json.dumps(dict(snapshot_repeat=snapshots, authorization="NOT_ESTABLISHED"), indent=2, allow_nan=False))
        return
    require(bool(args.manifest and args.collection), "Provide both a split manifest and collection directory")
    manifest = read_json(args.manifest)
    registered = check_manifest(manifest, args.library)
    historical = None
    if args.historical_qualification is not None:
        historical = read_json(args.historical_qualification)["gradient"]["start_frames"]
        excluded = manifest.get("anchor_exclusions", {}).get("frames", [])
        require(len(set(historical)) == 12 and set(historical) <= set(excluded),
                "Frozen V1-E.1 exclusions do not cover the 12 historical anchors")
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation

    torch.set_num_threads(1)
    items = [audit_collection(path, manifest, registered, torch, np, Rotation) for path in args.collection]
    reports_by_hash = {canonical_hash(row[3]): row[3] for row in items}
    ranges = sorted((lo, hi, evidence["split"]) for evidence, *_ in items for lo, hi in [evidence["original_episode_range"]])
    require(all(a[1] <= b[0] for a, b in zip(ranges[:-1], ranges[1:], strict=True)),
            "The same original physical episodes were acquired twice")
    for _, _, method, _ in items:
        previous = method["previous_report_sha256"]
        if method["extension"]:
            require(previous in reports_by_hash, "Provide the original training report before auditing an extension")
            original = reports_by_hash[previous]
            require(original["split"] == "train" and not all(original["strong_rotation_quota_met"])
                    and method["episode_offset"] >= original["original_episode_end_offset"]
                    and method["earlier_attempted_controls"] == original["cumulative_attempted_controls"],
                    "Cumulative budget or coverage missed extension prerequisites")
    gradient = forecast = gate = None
    if args.gradient_report is not None or args.qualification_dir is not None:
        qualified = [(evidence, data) for evidence, data, *_ in items if evidence["split"] == "qualification"]
        require(len(qualified) == 1, "Gradient check needs exactly one untouched qualification acquisition")
        collection_receipt, held_out = qualified[0]
        qpath = args.qualification_dir
        gradient_report = args.gradient_report if qpath is None else qpath / "contact_gradient.json"
        gradient_evidence = args.gradient_evidence if qpath is None else qpath / "contact_gradient_evidence.pt"
        gradient = audit_gradient(read_json(gradient_report), take(gradient_evidence, torch), held_out, np)
        if qpath is not None:
            require(collection_receipt["diagnostic_only"] is False and collection_receipt["snapshot_receipt_sha256"],
                    "Formal qualification lacks a nondiagnostic collection and qualified snapshot provenance")
            if snapshots:
                require(any(row["fixture_report_sha256"] == collection_receipt["snapshot_receipt_sha256"]
                            and row["status"] == "PASS" and row["cross_lane_qualified_for_fixture"] for row in snapshots),
                        "Formal acquisition references an unqualified snapshot fixture")
            forecast_evidence = qpath / "contact_prediction_evidence.pt"
            raw_forecast = take(forecast_evidence, torch) if forecast_evidence.is_file() else None
            forecast = audit_forecast(read_json(qpath / "contact_prediction.json"), held_out, np,
                                      raw=raw_forecast, rotation=Rotation)
            usefulness_dir = qpath / "usefulness"
            if not (usefulness_dir / "contact_usefulness_raw.pt").is_file():
                usefulness_dir = qpath
            usefulness_path = usefulness_dir / "contact_usefulness_raw.pt"
            collection_path = next(path for path, item in zip(args.collection, items, strict=True) if item[0]["split"] == "qualification")
            usefulness = (audit_usefulness(usefulness_dir, collection_path, manifest, torch, np)
                          if usefulness_path.is_file() else None)
            gate = audit_decision(qpath, forecast, gradient, args.selection, usefulness)
    result = dict(
        manifest_sha256=canonical_hash(manifest), collections=[item[0] for item in items],
        historical_receipt_sha256=digest(args.historical_qualification) if historical is not None else None,
        total_attempted_physical_controls=sum(item[0]["attempted"] for item in items), gradient=gradient,
        forecast=forecast, reported_decision=gate, snapshot_repeat=snapshots,
        primary_four_step_gradient_pass=gradient["4"]["passed"] if gradient is not None else None,
        authorization="NOT_ESTABLISHED",
        scope="This audit proves emitted contact snapshots and response accounting. Four-step forecast, both-hand support, reward usefulness and post-training real policy evidence require their own independent receipts.",
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
