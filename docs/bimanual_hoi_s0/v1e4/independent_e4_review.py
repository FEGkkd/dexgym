"""Recompute V1-E.4 physical pair, matched-training, and common-tape evidence on CPU."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


HORIZONS = (1, 2, 4, 8)
CHANNELS = ("object_position", "object_rotation", "object_linear_velocity", "object_angular_velocity")
FIELDS = (slice(116, 119), slice(119, 128), slice(128, 131), slice(131, 134))
FLOORS = np.array((5e-5, np.deg2rad(.05), .005, .05))
LEFT = (*range(20), 40, 41, 42, 46, 47, 48)
RIGHT = (*range(20, 40), 43, 44, 45, 49, 50, 51)
ARMS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}
NORMALIZERS = ("input_mean", "input_std", "delta_mean", "delta_std", "error_scale",
               "error_scale_floor", "normalization_count")
SEED_CHECKPOINT = "a389aec289dfa5c444f88c79b5c3268cc7edb6b8845cb0d3d9886398ef65108b"


def require(ok, text):
    if not ok:
        raise ValueError(text)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def tensor_file(path):
    import torch

    return torch.load(path, weights_only=True, map_location="cpu")


def equal(actual, reported, name):
    require(np.array_equal(actual, np.asarray(reported)), f"{name}: independent values differ")


def prefix(condition):
    return np.logical_and.accumulate(condition, axis=1)


def objects(after, before, mask):
    """Use the world-frame relative orientation R_after R_before^T."""
    size = after.shape[:-1]
    result = np.zeros((*size, 4, 3))
    left, right = np.asarray(after[mask], dtype=float), np.asarray(before[mask], dtype=float)
    if not len(left):
        return result
    for axis in (0, 2, 3):
        result[..., axis, :][mask] = left[:, FIELDS[axis]] - right[:, FIELDS[axis]]
    later = left[:, FIELDS[1]].reshape(-1, 3, 3)
    earlier = right[:, FIELDS[1]].reshape(-1, 3, 3)
    result[..., 1, :][mask] = Rotation.from_matrix(later @ earlier.swapaxes(-1, -2)).as_rotvec()
    return result


def episode_lineage(candidate, registration, manifest, end):
    ep = np.asarray(candidate["original_episode_id"])
    root = np.asarray(candidate["reset_frame"])
    cursor = np.asarray(candidate["reference_cursor"])
    tick = np.asarray(candidate["acquisition_control"])
    worlds = np.asarray(candidate["source_world"])
    role = manifest["splits"][registration["split"]]
    offset = ep - role["original_episode_id_start"]
    begin = registration["episode_offset"]
    require(((offset >= begin) & (offset < end)).all(), "Source episode outside the registered ordinal range")
    equal(root, np.array(role["episode_start_frames"])[offset], "Registered reset frame")
    equal(cursor, root + tick, "Physical acquisition cursor")
    equal(worlds, (offset - begin) % registration["num_envs"], "Original source world")
    excluded = manifest.get("anchor_exclusions", {}).get("frames", ())
    require(not np.isin(root, excluded).any() and not np.isin(cursor, excluded).any(),
            "Registered history exclusion was not preserved")
    require((tick > 0).all() and (tick <= manifest["rollout_steps"]).all()
            and (tick % manifest["capture_stride"] == 0).all(), "Invalid snapshot age")
    fits = np.logical_or.reduce([(root >= lo) & (cursor + manifest["branch_steps"] < hi)
                                 for lo, hi in role["reference_ranges"]])
    require(fits.all(), "An archived branch can cross the locked reference split")
    return ep, cursor


def solver_restores(source, packet, name):
    witness = packet["restored_snapshot"]
    fields, restored = source["fields"], witness["fields"]
    require(source["backend"] == witness["backend"] == "cuda"
            and fields.keys() == restored.keys()
            and {"physics.qpos", "physics.qvel", "physics.qacc_warmstart", "progress.cursor"} <= fields.keys(),
            f"{name}: missing measured Warp solver restore witnesses")
    source_rows = np.asarray(packet["source_snapshot_rows"])
    selected = np.repeat(source_rows, 4)
    exact = np.ones((len(source_rows), 4), bool)
    for key, capture in restored.items():
        actual = np.asarray(capture).reshape(len(selected), -1)
        expected = np.asarray(fields[key])[selected].reshape(len(selected), -1)
        agrees = ((actual == expected) & np.isfinite(actual) & np.isfinite(expected)).all(1).reshape(-1, 4)
        equal(agrees, packet["solver_match_fields"][key], f"{name} exact {key}")
        exact &= agrees
    equal(exact, packet["solver_match"], f"{name} exact restore")
    return exact


def pair_labels(packet, exact, name):
    trace = {key: np.asarray(value) for key, value in packet["trace"].items()}
    score = packet["scores"]
    flags = trace["flags"]
    elapsed = trace["elapsed_seconds"]
    equal(flags[..., 0], np.isfinite(elapsed) & (np.abs(elapsed - .02) <= 2e-5), f"{name} recorded control clock")
    physically_valid = prefix((flags[..., 0] & ~flags[..., 1:].any(-1)).all(-1))
    equal(physically_valid, score["continuous_valid"], f"{name} valid prefix")
    valid = physically_valid & exact.all(1)[:, None]
    x, auxiliary = (np.asarray(packet["initial"][key]) for key in ("state", "auxiliary"))
    valid &= ((x == x[:, :1]).all((1, 2)) & (auxiliary == auxiliary[:, :1]).all((1, 2)))[:, None]
    state, issued = trace["state"], trace["issued_command"]
    valid &= prefix(np.isfinite(state).all((2, 3)) & np.isfinite(issued).all((2, 3)))
    normalized = trace["normalized_issued_residual"]
    hand_response = (normalized[:, 0, 2] - normalized[:, 0, 3]) * .5
    measured = np.stack([np.abs(hand_response[:, axes]).max(-1) >= .02 for axes in (LEFT, RIGHT)], -1)
    directions = np.asarray(packet["directions"])
    expected = np.stack([(directions[:, axes] != 0).any(-1) for axes in (LEFT, RIGHT)], -1)
    equal(measured, score["actual_excited_hand"], f"{name} executed excitation")
    equal(expected, score["expected_hand"], f"{name} requested excitation")
    excited = (measured == expected).all(-1) & expected.any(-1)
    contacts = trace["contact_fraction"] > 0
    cross = prefix((contacts == contacts[:, :, :1]).reshape(*valid.shape, -1).all(-1))
    before = (np.asarray(packet["candidate"]["contact_fraction"]) > 0).any(-1)
    temporal = prefix((contacts[:, :, 0].any(-1) == before[:, None]).all(-1))
    equal(cross, score["unchanged_contact_regions"], f"{name} cross-branch contact signature")
    signature = trace["controller_signature"]
    curvature = np.linalg.norm(normalized[:, :, 2] + normalized[:, :, 3] - 2 * normalized[:, :, 0], axis=-1)
    span = np.linalg.norm(normalized[:, :, 2] - normalized[:, :, 3], axis=-1)
    stable = prefix((signature == signature[:, :, :1]).reshape(*valid.shape, -1).all(-1)
                    & (curvature <= .25 * span + 1e-5))
    equal(stable, score["stable_controller"], f"{name} smooth controller")
    raw, epsilon = trace["raw_action"], float(packet.get("epsilon", .08))
    equal(raw[:, 1:], np.broadcast_to(raw[:, 1:, :1], raw[:, 1:].shape), f"{name} fixed raw continuation")
    require(np.allclose(raw[:, 0, 2] - raw[:, 0, 3], 2 * epsilon * directions, atol=2e-6, rtol=0),
            f"{name} archived raw actions lack the registered one-pulse amplitude")
    tail = np.abs(issued[:, 1:] - issued[:, 1:, :1]).reshape(len(valid), issued.shape[1] - 1, -1).max(-1)
    same = valid & prefix(np.column_stack((np.ones(len(valid), bool), tail <= 2e-5)))
    domain = valid & excited[:, None]
    response = objects(state[:, :, 2], state[:, :, 3], domain) * .5
    noise = objects(state[:, :, 1], state[:, :, 0], domain)
    response_norm = np.linalg.norm(response, axis=-1)
    limits = np.maximum(FLOORS, 5 * np.linalg.norm(noise, axis=-1))
    strong = (response_norm >= limits) & domain[..., None]
    smooth = domain & cross & temporal & stable
    switch = domain & ~(cross & temporal)
    return dict(valid=valid, expected=expected, excited=domain, smooth=smooth, switch=switch, strong=strong,
                same=same, elapsed=elapsed, pulse_response=response, epsilon=epsilon)


def sum_receipts(paths, outcomes, cost, *, attempt_field="attempted_controls", completed_field="completed_controls"):
    for path in paths:
        row = read(path)
        require(row[attempt_field] == cost, f"{path.name} does not count all physical worlds")
        completed = row[completed_field]
        require(0 <= completed <= cost and completed * 10 <= row["physical_solver_substeps"] <= cost * 10,
                f"{path.name} has impossible 500 Hz/50 Hz solve counts")
        outcomes.update(attempted=cost, completed=completed, substeps=row["physical_solver_substeps"])


def pair_audit(root, manifest):
    registration = read(root / "registration.json")
    report = read(root / "collection_report.json")
    summary_path = root / "paired_response_report.json"
    coverage = read(summary_path)["coverage"] if summary_path.exists() else None
    manifest_hash = sha256((json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
    require(registration["split_manifest_sha256"] == report["manifest_sha256"] == manifest_hash
            and report["split"] == registration["split"] and report["passes_action_gradient_gate"] is False,
            "Acquisition does not match split registration or claims a training-side formal pass")
    worlds, rounds = registration["num_envs"], registration["registered_acquisition_rounds"]
    end = registration["episode_offset"] + rounds * worlds
    require(end == report["original_episode_end_offset"], "Registered episode reservation count differs")
    snapshots = sorted(root.glob("acquisition-*-snapshot.pt"))
    acquisitions = sorted(root.glob("acquisition-[0-9][0-9][0-9].json"))
    branches = sorted(root.glob("branches-*.pt"))
    amplitudes = sorted(root.glob("amplitude-*.pt"))
    same = root / "same-world-audit.json"
    require(len(acquisitions) == rounds and len(branches) == report["probe_packets"], "Missing planned physical records")
    base_cost, cost = worlds * manifest["rollout_steps"], worlds * manifest["branch_steps"]
    physical = Counter()
    sum_receipts(acquisitions, physical, base_cost)
    require(report["acquisition_attempted_controls"] == physical["attempted"], "Warm acquisition rows are missing")
    for i, meta_path in enumerate(acquisitions):
        recorded = read(meta_path)
        measured = tensor_file(meta_path.with_suffix(".pt"))
        elapsed = np.asarray(measured["trace"]["elapsed_seconds"])
        require(elapsed.shape == (manifest["rollout_steps"], worlds), "Missing all-lane warm controls")
        completed = np.isfinite(elapsed) & (np.abs(elapsed - .02) <= 2e-5)
        solved = np.rint(np.where(np.isfinite(elapsed), elapsed, 0.) / .002).clip(min=0)
        equal(completed, np.asarray(measured["trace"]["flags"])[..., 0], f"{meta_path.name} warm control clocks")
        require((int(completed.sum()), int(solved.sum())) ==
                (recorded["completed_controls"], recorded["physical_solver_substeps"]),
                f"{meta_path.name} warm cost differs from raw all-lane solve clocks")
        role = manifest["splits"][registration["split"]]
        block_start = registration["episode_offset"] + i * worlds
        block = np.arange(block_start, block_start + worlds)
        equal(measured["original_episode_id"], role["original_episode_id_start"] + block, f"{meta_path.name} episode tape")
        equal(measured["reset_frame"], np.asarray(role["episode_start_frames"])[block], f"{meta_path.name} reset tape")
    sum_receipts([path.with_suffix(".json") for path in branches + amplitudes], physical, cost)
    if same.exists():
        sum_receipts([same], physical, 4 * cost, attempt_field="attempted_physical_controls",
                     completed_field="completed_physical_controls")
        require(read(same)["used_for_training"] is False, "Diagnostic same-world replay entered training")
    require(bool(report["same_world_audit"]) == same.exists(), "Same-world repeat footprint differs")
    require(report.get("alternate_amplitude_packets", 0) == len(amplitudes)
            and report.get("alternate_amplitude_attempted_controls", 0) == len(amplitudes) * cost,
            "Supplementary amplitude cost is missing or duplicated")
    require(tuple(physical[k] for k in ("attempted", "completed", "substeps")) ==
            tuple(report[k] for k in ("attempted_controls", "completed_controls", "physical_solver_substeps"))
            and physical["attempted"] <= registration["budget"], "Overall physical cost does not conserve")
    candidate_count, source_episodes, cases = 0, set(), []
    for origin in snapshots:
        archive = tensor_file(origin)
        ep, cursor = episode_lineage(archive["candidate"], registration, manifest, end)
        equal(archive["snapshot"]["fields"]["progress.cursor"], cursor, f"{origin.name} physical cursor")
        candidate_count += len(ep)
        source_episodes.update(ep.tolist())
    require(candidate_count == report["source_candidate_states"], "Missing registered source snapshots")
    last_origin, origin_packet = None, None
    selected_controls = 0
    primary_pulses = {}
    repeat_pulses = []
    amplitude_parents = {read(path.with_suffix(".json"))["parent_packet"] for path in amplitudes}
    for path in branches + amplitudes:
        meta = read(path.with_suffix(".json"))
        origin = root / f"{meta['source_snapshot_id']}-snapshot.pt"
        if origin != last_origin:
            origin_packet = tensor_file(origin)
            last_origin = origin
        packet = tensor_file(path)
        rows = np.asarray(packet["source_snapshot_rows"])
        for name, values in packet["candidate"].items():
            equal(values, np.asarray(origin_packet["candidate"][name])[rows], f"{path.name} source {name}")
        exact = solver_restores(origin_packet["snapshot"], packet, path.name)
        labels = pair_labels(packet, exact, path.name)
        pulse = labels.pop("pulse_response") / labels.pop("epsilon")
        support = labels["strong"] & labels["smooth"][..., None]
        if path in amplitudes:
            require(float(packet["epsilon"]) == .04 and meta["used_for_training"] is False,
                    "Alternate amplitude is not the preregistered diagnostic")
            first_origin, first_rows, direction, previous_pulse, previous_support = primary_pulses[meta["parent_packet"]]
            require(first_origin == origin, f"{path.name}: alternate scale started from a different physical snapshot")
            equal(rows, first_rows, f"{path.name} amplitude source rows")
            equal(packet["direction_id"], direction, f"{path.name} amplitude direction")
            repeat_pulses.append((previous_pulse, pulse, previous_support & support))
            continue
        branch_id = int(path.stem.removeprefix("branches-"))
        if branch_id in amplitude_parents:
            primary_pulses[branch_id] = origin, rows, np.asarray(packet["direction_id"]), pulse, support
        elapsed = labels.pop("elapsed")
        selected_controls += elapsed.size
        require(int(np.rint(np.where(np.isfinite(elapsed), elapsed, 0.) / .002).clip(min=0).sum())
                <= meta["physical_solver_substeps"],
                "Named physical branches exceed all-world clock accounting")
        labels.update(episode=np.asarray(packet["candidate"]["original_episode_id"]),
                      cursor=np.asarray(packet["candidate"]["reference_cursor"]),
                      direction=np.asarray(packet["direction_id"]))
        cases.append(labels)
    require(bool(cases), "No measured branch packets")
    data = {name: np.concatenate([case[name] for case in cases]) for name in cases[0]}
    identity = np.stack([data[name] for name in ("episode", "cursor", "direction")], -1)
    require(len(identity) == report["matched_probe_cases"] == len(np.unique(identity, axis=0)),
            "Number of original cases differs or an original snapshot direction repeats")
    results = {}
    left, right = data["expected"].T
    for horizon in HORIZONS:
        t = horizon - 1
        row = {name: int(data[entry][:, t].sum()) for name, entry in (
            ("complete", "valid"), ("excited", "excited"), ("same_followup_issued", "same"),
            ("smooth", "smooth"), ("finite_contact_switch", "switch"))}
        row["smooth_redecoded_unequal_followup"] = int((data["smooth"][:, t] & ~data["same"][:, t]).sum())
        row["group"] = {}
        for group, members in (("left", left & ~right), ("right", right & ~left), ("bilateral", left & right)):
            for kind in ("smooth", "switch"):
                eligible = data["strong"][:, t] & (data[kind][:, t] & members)[:, None]
                row["group"].setdefault(group, {})[kind] = {
                    axis: dict(cases=int(mask.sum()), episodes=len(np.unique(data["episode"][mask])))
                    for axis, mask in zip(CHANNELS, eligible.T, strict=True)}
        if coverage:
            original = coverage["horizons"][str(horizon)]
            for name in ("complete", "excited", "same_followup_issued", "smooth", "finite_contact_switch"):
                equal(row[name], original[name], f"H{horizon} {name}")
            for group, values in row["group"].items():
                for kind, stats in values.items():
                    threshold_key = "smooth_strong" if kind == "smooth" else "finite_switch_strong"
                    equal([item["cases"] for item in stats.values()], original["group"][group][threshold_key],
                          f"H{horizon} {group} {kind} strength")
        results[str(horizon)] = row
    amplitude = {}
    if repeat_pulses:
        primary, half, support = map(np.concatenate, zip(*repeat_pulses, strict=True))
        for h in HORIZONS:
            amplitude[str(h)] = {}
            for index, channel in enumerate(CHANNELS):
                valid = support[:, h - 1, index]
                a, b = primary[valid, h - 1, index], half[valid, h - 1, index]
                norm_a, norm_b = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
                cos = np.einsum("ij,ij->i", a, b) / (norm_a * norm_b)
                amplitude[str(h)][channel] = dict(cases=len(a), cosine_median=percentile(cos, .5),
                                                  normalized_magnitude_ratio_median=percentile(norm_b / norm_a, .5))
    return dict(role=registration["split"], source_episode_bounds=[registration["episode_offset"], end],
                distinct_captured_source_episodes=len(source_episodes), captured_snapshots=candidate_count,
                matched_cases=len(identity), named_branch_controls=selected_controls, physical=dict(physical),
                cost_scope="Warm all-lane clocks and named branch clocks recomputed; receipt supplies branch filler clocks",
                alternate_amplitude_packets=len(amplitudes), amplitude_diagnostic=amplitude, horizons=results)


def hash_tensors(data):
    state = sha256()
    for name, value in sorted(data.items()):
        array = np.asarray(value)
        state.update(str(name).encode())
        state.update(str(array.dtype).encode())
        state.update(repr(array.shape).encode())
        state.update(array.tobytes())
    return state.hexdigest()


def named(values):
    result = {}
    for value in values:
        label, separator, item = value.partition("=")
        require(separator and item and label not in result, f"Expected a separate LABEL=VALUE, got {value}")
        result[label] = item
    return result


def matched_arms(directories, checkpoints, initial):
    require(set(directories) == ARMS.keys(), "Matched verification requires all A/B/C/D directories")
    config = {arm: read(root / "config.json") for arm, root in directories.items()}
    invariant = ("train", "development", "pair_train", "pair_development", "seed", "reference_sha256", "split_manifest_sha256",
                 "initial_update", "initial_sha256", "learning_rate", "optimizer", "clip", "matmul", "batch", "pair_batch",
                 "window_schedule", "pair_horizons", "keypoint_weight", "normalization", "dev_windows", "repetition_cap",
                 "backend", "selection_weights", "max_ordinary_regression")
    invariant_base = {key: config["A"][key] for key in invariant}
    expected_initial = None
    if initial is not None:
        require(digest(initial) == SEED_CHECKPOINT, "Input initializer is not the registered D0-14k checkpoint")
        payload = tensor_file(initial)
        require(payload["update"] == 14000, "Frozen initializer optimizer milestone mismatch")
        expected_initial = hash_tensors({key: payload["model"][key] for key in NORMALIZERS})
        del payload
    for arm, row in config.items():
        require({key: row[key] for key in invariant} == invariant_base, f"Unmatched 2x2 contract in arm {arm}")
        balance, response = ARMS[arm]
        require(row["balanced"] == balance and (row["response_weight"] > 0 if response else row["response_weight"] == 0),
                f"Arm {arm} changed its declared factorial treatment")
        require(row["initial_sha256"] == SEED_CHECKPOINT and row["initial_update"] == 14000
                and row["optimizer"] == "fresh Adam"
                and all(row[key] == 0 for key in ("actor_updates", "critic_updates", "policy_updates")),
                f"Arm {arm} has an inadmissible optimizer origin or a policy update")
    require(config["C"]["response_weight"] == config["D"]["response_weight"], "Response treatment weights differ")
    results, same_normalizer = {}, set()
    for tick in checkpoints:
        rows = {}
        for arm, root in directories.items():
            path = root / f"wm_{tick:05d}.pt"
            receipt = read(path.with_suffix(".json"))
            _require_sha = digest(path)
            require(receipt["checkpoint_sha256"] == _require_sha, f"{arm} H{tick} checkpoint hash differs")
            payload = tensor_file(path)
            require(payload["update"] == receipt["update"] == tick and payload["identity"] == config[arm],
                    f"{arm} optimizer checkpoint and immutable config differ")
            require(all(payload[k] == 0 for k in ("actor_updates", "critic_updates", "policy_updates")),
                    f"{arm} checkpoint records a policy-side update")
            step_counts = [int(np.asarray(value["step"])) for value in payload["optimizer"]["state"].values()]
            require(step_counts and set(step_counts) == {tick}, f"{arm} real Adam step counters differ from {tick}")
            normalizer = hash_tensors({key: payload["model"][key] for key in NORMALIZERS})
            same_normalizer.add(normalizer)
            counters = payload["summary"]["cumulative_counts"]
            expected_ordinary = config[arm]["batch"] * (8 * tick - 4 * (tick // 4))
            require(counters["ordinary_valid_steps"] == expected_ordinary, f"{arm} full physical windows do not match count")
            sampler = payload["extra_state"]
            pair = sampler["pairs"]
            ordinary = sampler["ordinary"]["horizons"]
            require(int(pair["draw_counts"].sum()) == tick * config[arm]["pair_batch"]
                    and sum(int(record["count"].sum()) for record in ordinary.values()) == tick * config[arm]["batch"],
                    f"{arm} sampler draw denominators differ from measured optimizer steps")
            ordinary_state = {str(h): item["count"] for h, item in ordinary.items()}
            pair_sha = hash_tensors({"counts": pair["draw_counts"], "generator": pair["generator"]})
            rows[arm] = dict(checkpoint_sha256=_require_sha, adam_state_tensors=len(step_counts), actual_adam_steps=tick,
                             frozen_normalizer_sha256=normalizer, measured_positions=counters,
                             pair_sampler_state_sha256=pair_sha, ordinary_sampler_state_sha256=hash_tensors(ordinary_state))
            sampling_path = root / f"sampling_{tick:05d}.json"
            if sampling_path.exists():
                sampled = read(sampling_path)["ordinary"]["horizons"]
                rows[arm]["sampling"] = {h: {group: item["actual_draws"] for group, item in metric["strata"].items()}
                                         for h, metric in sampled.items()}
            del payload
        require(len({r["pair_sampler_state_sha256"] for r in rows.values()}) == 1,
                f"At step {tick}, pair draws changed with factorial arm")
        require(len({(r["measured_positions"]["pair_valid_steps"], r["measured_positions"]["pair_smooth_responses"],
                      r["measured_positions"]["pair_switch_responses"]) for r in rows.values()}) == 1,
                f"At step {tick}, paired effective supervision budgets differ")
        for first, second in (("A", "C"), ("B", "D")):
            key = "ordinary_sampler_state_sha256"
            require(rows[first][key] == rows[second][key], f"{first}/{second}: response weight affected ordinary draws")
        results[str(tick)] = rows
    require(len(same_normalizer) == 1 and (expected_initial is None or same_normalizer == {expected_initial}),
            "Training normalizers differ across cells, milestones or frozen initialization")
    return dict(matched_config=invariant_base, independently_bound_to_initial_normalizer=initial is not None, milestones=results)


def percentile(values, q=.95):
    return float(np.quantile(values, q)) if len(values) else None


def condition_effects(values, episodes, draws, seed, *, q):
    """Measure all factorial contrasts with common episode-resampled window sets."""
    x = np.column_stack([values[arm] for arm in ARMS])
    finite = np.isfinite(x).all(1)
    x = x[finite]
    eps = episodes[finite]
    clusters = [np.flatnonzero(eps == episode) for episode in np.unique(eps)]
    result = dict(valid_shared_windows=len(x), rejected_nonfinite=int((~finite).sum()), episodes=len(clusters))
    if not len(x):
        return result
    contrast = np.array([[-.5, .5, -.5, .5], [-.5, -.5, .5, .5], [1., -1., -1., 1.]])
    labels = ("balanced_sampling", "response_supervision", "interaction")
    def score(sample):
        return sample.mean(axis=0) if q is None else np.quantile(sample, q, axis=0)

    scores = score(x)
    result["per_arm"] = dict(zip(ARMS, scores.tolist(), strict=True))
    effects = contrast @ scores
    result["effects"] = {name: {"delta": float(value), "ci95": None}
                         for name, value in zip(labels, effects, strict=True)}
    if len(clusters) > 1 and draws:
        rng = np.random.default_rng(seed)
        sampled = []
        for _ in range(draws):
            indices = np.concatenate([clusters[k] for k in rng.integers(len(clusters), size=len(clusters))])
            sampled.append(contrast @ score(x[indices]))
        intervals = np.quantile(sampled, (.025, .975), axis=0).T
        for name, bounds in zip(labels, intervals, strict=True):
            result["effects"][name]["ci95"] = bounds.tolist()
    return result


def finite_factorial(tape, estimate, gradients, draws, seed):
    if gradients is None:
        return {"status": "MISSING_REPEAT_NOISE_WITNESS"}
    measured = np.asarray(tape["measured"])
    case = np.asarray(tape["source_case"])
    arm = np.asarray(tape["arm"])
    plus, minus = np.flatnonzero(arm == 2), np.flatnonzero(arm == 3)
    equal(case[plus], case[minus], "Measured plus/minus source-case ordering")
    episode = np.asarray(tape["episode_id"])[plus, 0]
    direction = np.asarray(tape["direction_id"])[plus]
    equal(episode, np.asarray(gradients["episode"])[case[plus]], "Finite-pulse physical episode vs repeat witness")
    equal(direction, np.asarray(gradients["direction_id"])[case[plus]], "Finite-pulse direction vs repeat witness")
    equal(np.asarray(tape["cursor"])[plus, 0], np.asarray(gradients["reference_cursor"])[case[plus]], "Finite-pulse reference cursor vs repeat witness")
    valid = np.asarray(tape["mask"])
    mode = np.asarray(tape["contact_mode"])
    initial_mode = np.asarray(tape["current_contact_mode"])[plus, 0]
    hand_masks = {"overall": np.ones_like(direction, dtype=bool),
                  "left": np.isin(direction, (*LEFT, 52, 54)),
                  "right": np.isin(direction, (*RIGHT, 53, 55)),
                  "bilateral": np.isin(direction, (56, 57, 58, 59))}
    result = {}
    for h in (1, 4):
        t = h - 1
        use = valid[plus, t] & valid[minus, t]
        switch = ((mode[plus, :h] != mode[minus, :h]) | (mode[plus, :h] != initial_mode[:, None])
                  | (mode[minus, :h] != initial_mode[:, None])).any(-1)
        physical = objects(measured[plus, t], measured[minus, t], use) * .5
        group_results = {}
        result[str(h)] = group_results
        for label, selected in hand_masks.items():
            for suffix, switch_rule in (("all", np.ones_like(use)), ("switch", switch), ("stable_hand_mode", ~switch)):
                row = group_results[f"{label}/{suffix}"] = {}
                for i, channel in enumerate(CHANNELS[:2]):
                    noise = np.asarray(gradients["horizons"][str(h)]["noise"][channel])[case[plus]]
                    norm = np.linalg.norm(physical[:, i], axis=-1)
                    support = use & selected & switch_rule & (norm >= np.maximum(FLOORS[i], 5 * np.linalg.norm(noise, axis=-1)))
                    truth = physical[support, i]
                    reference = norm[support]
                    metrics = {"direction_agreement": {}, "cosine": {}, "response_magnitude_ratio": {},
                               "relative_vector_error": {}, "magnitude_error": {}}
                    for name, prediction in estimate.items():
                        defined = support & np.isfinite(prediction[plus, t]).all(-1) & np.isfinite(prediction[minus, t]).all(-1)
                        drift = objects(prediction[plus, t], prediction[minus, t], defined)[:, i] * .5
                        pred = np.where(defined[:, None], drift, np.nan)[support]
                        norm_pred = np.linalg.norm(pred, axis=-1)
                        axes = np.abs(truth).argmax(-1) if len(truth) else np.array([], dtype=int)
                        target_component = truth[np.arange(len(truth)), axes]
                        model_component = pred[np.arange(len(truth)), axes]
                        agreement = np.sign(model_component) == np.sign(target_component)
                        metrics["direction_agreement"][name] = np.where(np.isfinite(model_component), agreement, np.nan)
                        metrics["cosine"][name] = np.einsum("ij,ij->i", pred, truth) / np.maximum(norm_pred * reference, 1.e-16)
                        ratios = norm_pred / reference
                        metrics["response_magnitude_ratio"][name] = ratios
                        metrics["magnitude_error"][name] = np.abs(ratios - 1.)
                        metrics["relative_vector_error"][name] = np.linalg.norm(pred - truth, axis=-1) / reference
                    row[channel] = {name: condition_effects(
                        values, episode[support], draws, seed, q=None if name == "direction_agreement" else .5)
                        for name, values in metrics.items()}
    return dict(estimand="paired finite response along actual issued tapes, not a local JVP",
                strata="measured control-interval hand load changes", horizons=result)


def evaluation(root, mapping, draws, seed):
    report = read(root / "qualification.json")
    require(all(report.get(key, 0) == 0 for key in ("actor_updates", "critic_updates", "policy_updates")),
            "Report contains Actor or Critic learning")
    require(set(mapping) == ARMS.keys(), "Four-way contrasts require one qualification model name per arm")
    packs = {arm: tensor_file(root / "predictions" / f"{name}.pt") for arm, name in mapping.items()}
    raw = tensor_file(root / "physical_tapes.pt")
    witness = root / "physical_gradients.pt"
    gradients = tensor_file(witness) if witness.is_file() else None
    results = {}
    for cohort, tape in raw.items():
        if cohort == "contact_perturbed":
            estimates = {arm: np.asarray(package[cohort]) for arm, package in packs.items()}
            results[cohort] = finite_factorial(tape, estimates, gradients, draws, seed)
            continue
        true = np.asarray(tape["measured"])
        initial = np.asarray(tape["initial"])
        valid = np.asarray(tape["mask"])
        episode = np.asarray(tape["episode_id"])[:, 0]
        estimate = {arm: np.asarray(package[cohort]) for arm, package in packs.items()}
        require(all(value.shape == true.shape for value in estimate.values()), "Physical and predicted tapes differ in axes")
        groups = {}
        for h in (1, 4):
            if h > valid.shape[1]:
                continue
            t = h - 1
            use = valid[:, t]
            groups[str(h)] = {}
            mode = np.asarray(tape["end_contact_mode"] if "end_contact_mode" in tape else tape["contact_mode"])
            known = np.asarray(tape["contact_label_valid"])
            first = np.asarray(tape["current_contact_mode"])[:, 0]
            first_known = np.asarray(tape["current_contact_known"])[:, 0]
            stable_right = (first == 2) & first_known & ((mode[:, :h] == 2) & known[:, :h]).all(-1)
            onset = first_known & known[:, 0] & ((first & 2) == 0) & ((mode[:, 0] & 2) > 0)
            subgroups = {"all": use, "stable_right": use & stable_right}
            if h == 1:
                subgroups["right_onset"] = use & onset
            for group, mask in subgroups.items():
                metrics = {"position_mm": {}, "rotation_deg": {}, "angular_velocity_rad_s": {}}
                changed = {}
                for arm, forecast in estimate.items():
                    defined = mask & np.isfinite(forecast[:, t]).all(-1)
                    errors = objects(forecast[:, t], true[:, t], defined)
                    errors = np.where(defined[:, None], np.linalg.norm(errors, axis=-1), np.nan)[mask]
                    for label, count, scale in (("position_mm", 0, 1000.), ("rotation_deg", 1, 180 / np.pi),
                                                ("angular_velocity_rad_s", 3, 1.)):
                        metrics[label][arm] = errors[:, count] * scale
                    if group == "right_onset":
                        forecast_change = np.linalg.norm(forecast[mask, 0, 131:134] - initial[mask, 131:134], axis=-1)
                        true_change = np.linalg.norm(true[mask, 0, 131:134] - initial[mask, 131:134], axis=-1)
                        changed[arm] = forecast_change - true_change
                cases = dict(physical_windows=int(mask.sum()), physical_episodes=len(np.unique(episode[mask])),
                             errors={label: condition_effects(values, episode[mask], draws, seed, q=.95)
                                     for label, values in metrics.items()})
                if changed:
                    cases["angular_velocity_signed_change_bias_rad_s"] = condition_effects(
                        changed, episode[mask], draws, seed, q=.5)
                groups[str(h)][group] = cases
        results[cohort] = groups
    return dict(split=report["split"], protocol_status=report["status"], common_tape_sha256=digest(root / "physical_tapes.pt"),
                models=mapping, cohorts=results)


def audit_gradient(root, report):
    path = root / "physical_gradients.pt"
    if not path.is_file() or report["gradients"] is None:
        return None
    record = tensor_file(path)
    horizon = record["horizons"]["4"]
    horizon_index = list(record["horizons"]).index("4")
    eligible = np.asarray(horizon["eligible"])
    axis = np.asarray(record["direction_id"])
    episode = np.asarray(record["episode"])
    epsilon = np.asarray(record["epsilon"])
    pose_fields = ("object_position", "object_rotation")
    channels = {}
    for group, mask in (("all", eligible), ("left", eligible & np.isin(axis, LEFT)),
                        ("right", eligible & np.isin(axis, RIGHT))):
        channels[group] = {}
        for name, floor in zip(pose_fields, FLOORS[:2], strict=True):
            truth = np.asarray(horizon["truth"][name])
            noise = np.asarray(horizon["noise"][name])
            model = np.asarray(record["raw_action_jvp"][name])[horizon_index]
            physical = np.linalg.norm(truth * epsilon[:, None], axis=-1)
            strong = eligible & (physical >= np.maximum(5 * np.linalg.norm(noise, axis=-1), floor))
            equal(strong, horizon["strong"][name], f"H4 physical {name} floor")
            strong &= mask
            finite = np.isfinite(model).all(-1)
            used = strong & finite
            t, g = truth[used], model[used]
            col = np.abs(t).argmax(-1) if len(t) else np.empty(0, dtype=int)
            row = np.arange(len(t))
            agreement = float((np.sign(g[row, col]) == np.sign(t[row, col])).mean()) if len(t) else None
            norms = np.maximum(np.linalg.norm(g, axis=-1), 1e-8) * np.maximum(np.linalg.norm(t, axis=-1), 1e-8)
            cosine = percentile(np.einsum("ij,ij->i", t, g) / norms, .5)
            nonfinite = int((strong & ~finite).sum())
            source = report["gradients"]["horizons"]["4"]["groups"][group][name]
            equal((len(t), nonfinite), (source["compared"], source["nonfinite_model_response"]), f"H4 {group}/{name} denominator")
            for value, key in ((agreement, "direction_agreement"), (cosine, "cosine_median")):
                expected = source[key]
                require((value is None and expected is None) or
                        (value is not None and expected is not None and abs(value - expected) <= 2e-5),
                        f"H4 {group}/{name} {key} disagrees")
            channels[group][name] = dict(effective=len(t), episodes=len(np.unique(episode[used])), direction=agreement,
                                         cosine=cosine, nonfinite=nonfinite,
                                         passed=len(t) >= 24 and nonfinite == 0 and agreement >= .8 and cosine >= .7)
    passed = all(item["passed"] for group in channels.values() for item in group.values())
    require(passed == report["gradients"]["horizons"]["4"]["pass"], "H4 gradient gate differs")
    return dict(passed=passed, channels=channels)


def audit_locked_pose(root, report):
    model = report["primary"]
    tape = tensor_file(root / "physical_tapes.pt")
    forecast = tensor_file(root / "predictions" / f"{model}.pt")
    registry = report["registration"]
    receipt = report["models"][model]
    if "candidates" in registry:
        bound = receipt.get("checkpoint_sha256", receipt.get("weight_sha256"))
        require(bound == registry["candidates"][model]["checkpoint"]["sha256"],
                "Prediction receipt does not identify the locked candidate")
    results = {}
    for name, payload in tape.items():
        if name == "contact_perturbed":
            continue
        truth, predicted = np.asarray(payload["measured"]), np.asarray(forecast[name])
        require(truth.shape == predicted.shape, f"{name} checkpoint data axes mismatch")
        valid = np.asarray(payload["mask"])
        results[name] = {}
        for h in HORIZONS:
            if h > valid.shape[1]:
                continue
            t = h - 1
            use = valid[:, t]
            defines = use & np.isfinite(predicted[:, t]).all(-1)
            observed = np.linalg.norm(objects(predicted[:, t], truth[:, t], defines)[defines], axis=-1)
            claimed = receipt["predictions"][name][str(h)]["predictors"]["all"]
            row = dict(effective=int(defines.sum()), nonfinite=int((use & ~defines).sum()))
            for field, idx, scale in (("object_position_mm", 0, 1000.), ("object_rotation_deg", 1, 180 / np.pi)):
                stat = percentile(observed[:, idx] * scale)
                expected = claimed[field]
                require(expected["count"] == row["effective"] and expected["nonfinite"] == row["nonfinite"]
                        and ((expected["p95"] is None and stat is None) or (stat is not None and expected["p95"] is not None
                                                                          and abs(stat - expected["p95"]) < .01)),
                        f"{name} H{h} frozen candidate {field} disagrees")
                row[field] = stat
            row["keypoint_mm_reported"] = claimed["keypoint_mm"]["p95"]
            if h == 4 and name == "contact_stress":
                row["reported_keypoint_below_or_at_4mm"] = (
                    row["keypoint_mm_reported"] is not None and row["keypoint_mm_reported"] <= 4.
                    and claimed["keypoint_mm"]["nonfinite"] == 0)
                row["independently_measured_object_pose_pass"] = (
                    row["effective"] > 0 and row["nonfinite"] == 0 and row["object_position_mm"] <= 5
                    and row["object_rotation_deg"] <= 5)
            results[name][str(h)] = row
    return dict(primary=model, independently_recomputed="object position and world-frame SO(3) rotation",
                keypoint_scope="FK values from the reported task metric", cohorts=results)


def _contact_receipt(report, name):
    entries = [entry for entry in report["registration"]["contact"] if Path(entry["path"]).name == name]
    require(len(entries) == 1, f"Cannot uniquely bind locked contact receipt {name}")
    path = Path(entries[0]["path"])
    require(digest(path) == entries[0]["sha256"], f"Locked contact receipt changed: {path}")
    return path, read(path)


def _gradient_effect(model, truth, strong, episode):
    finite = np.isfinite(model).all(-1)
    use = strong & finite
    predicted, measured = model[use], truth[use]
    rows = np.arange(len(measured))
    axes = np.abs(measured).argmax(axis=-1) if len(rows) else rows
    agrees = np.sign(predicted[rows, axes]) == np.sign(measured[rows, axes])
    scale = np.maximum(np.linalg.norm(predicted, axis=-1), 1e-8) * np.maximum(np.linalg.norm(measured, axis=-1), 1e-8)
    cosine = np.einsum("ij,ij->i", measured, predicted) / scale
    return dict(strong_cases=int(strong.sum()), effective_responses=len(rows), nonfinite=int((strong & ~finite).sum()),
                unique_source_episodes=len(np.unique(episode[use])),
                direction_agreement=float(agrees.mean()) if len(rows) else None, cosine_median=percentile(cosine, .5))


def pool_gradients(roots):
    require(len(roots) >= 2, "Pooling requires the original and at least one independent extension")
    outputs, records, reservations, previous_episodes, seeds, lock = [], [], [], set(), set(), None
    for root in roots:
        report = read(root / "qualification.json")
        require(report["split"] == "qualification"
                and all(report.get(name, 0) == 0 for name in ("actor_updates", "critic_updates", "policy_updates")),
                "Supplemental gradient pooling accepts frozen qualification records only")
        candidate = report["models"][report["primary"]]
        registration = report["registration"]
        manifest_file = Path(registration["manifest"]["path"])
        require(digest(manifest_file) == registration["manifest"]["sha256"], "Contact split manifest bytes changed")
        manifest = read(manifest_file)
        this_lock = (candidate["checkpoint_sha256"], candidate["wm_sha256"], registration["manifest"]["sha256"],
                     report["gradients"]["protocol"])
        require(lock is None or this_lock == lock, "Pooled cohorts have different candidate weights, split, or gradient rules")
        lock = this_lock
        registration_path, acquisition = _contact_receipt(report, "registration.json")
        receipt_path, receipt = _contact_receipt(report, "collection_report.json")
        require(registration_path.parent == receipt_path.parent and
                acquisition["split"] == receipt["split"] == "qualification", "Pooled contact receipt source role differs")
        split_digest = sha256((json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
        require(acquisition["split_manifest_sha256"] == receipt["manifest_sha256"] == split_digest,
                "Pooled contact receipt canonical split digest differs")
        require(acquisition["seed"] not in seeds, "Original and supplemental sampling seeds repeat")
        seeds.add(acquisition["seed"])
        begin, end = acquisition["episode_offset"], receipt["original_episode_end_offset"]
        role = manifest["splits"]["qualification"]
        require(0 <= begin < end <= len(role["episode_start_frames"])
                and all(end <= first or begin >= last for first, last in reservations),
                "Original and supplemental contact episode reservations overlap")
        reservations.append((begin, end))
        reviewed = audit_gradient(root, report)
        require(reviewed is not None, f"{root} is missing actual H4 gradients")
        file = root / "physical_gradients.pt"
        raw = tensor_file(file)
        h4 = raw["horizons"]["4"]
        index = list(raw["horizons"]).index("4")
        episode = np.asarray(raw["episode"])
        frames = np.asarray(raw["reference_cursor"])
        direction = np.asarray(raw["direction_id"])
        keys = np.column_stack((episode, frames, direction))
        namespace = role["original_episode_id_start"]
        require(len(keys) == receipt["matched_probe_cases"] == len(np.unique(keys, axis=0))
                and ((episode >= namespace + begin) & (episode < namespace + end)).all(),
                "Raw H4 case identifiers do not match the locked independent physical reservation")
        legal_frames = np.logical_or.reduce([(frames >= low) & (frames + 4 < high)
                                             for low, high in role["reference_ranges"]])
        require(legal_frames.all(), "Pooled H4 rows do not remain inside the locked reference phase")
        unique_episodes = set(episode.tolist())
        require(not unique_episodes.intersection(previous_episodes), "A physical source episode repeats across pools")
        previous_episodes.update(unique_episodes)
        records.append((raw, h4, index))
        outputs.append(dict(directory=str(root), original_status=report["status"], registered_offsets=[begin, end],
                            seed=acquisition["seed"], source_episodes=len(unique_episodes), raw_sha256=digest(file),
                            separate_h4=reviewed))
    episode = np.concatenate([np.asarray(raw["episode"]) for raw, _, _ in records])
    direction = np.concatenate([np.asarray(raw["direction_id"]) for raw, _, _ in records])
    eligible = np.concatenate([np.asarray(h4["eligible"]) for _, h4, _ in records])
    analysis = {label: {} for label in ("raw_action_jvp", "issued_command_jvp")}
    for channel in CHANNELS[:2]:
        actual = np.concatenate([np.asarray(h4["truth"][channel]) for _, h4, _ in records])
        supported = np.concatenate([np.asarray(h4["strong"][channel]) for _, h4, _ in records])
        for label in analysis:
            predicted = np.concatenate([np.asarray(record[label][channel])[index] for record, _, index in records])
            for hand, select in (("all", eligible), ("left", eligible & np.isin(direction, LEFT)),
                                 ("right", eligible & np.isin(direction, RIGHT))):
                row = _gradient_effect(predicted, actual, supported & select, episode)
                analysis[label].setdefault(hand, {})[channel] = row
    raw_metrics = [row for hand in analysis["raw_action_jvp"].values() for row in hand.values()]
    passes = all(row["effective_responses"] >= 24 and row["nonfinite"] == 0
                 and row["direction_agreement"] >= .8 and row["cosine_median"] >= .7 for row in raw_metrics)
    return dict(status="SUPPLEMENTAL_POOLED_GRADIENT_DIAGNOSTIC", scopes=outputs,
                locked_checkpoint_sha256=lock[0], locked_world_model_sha256=lock[1], split_manifest_sha256=lock[2],
                unique_paired_source_episodes=len(previous_episodes), metrics=analysis,
                pooled_raw_h4_meets_arithmetic_thresholds=passes,
                decision_scope="Gradient arithmetic on frozen independent sources. Pose and R0 gates are separate.")


def audit_reward(root):
    path = root / "contact_usefulness_raw.pt"
    if not path.is_file():
        return None
    record = tensor_file(path)
    run = record["report"]
    gamma = run["gamma"]
    outcomes = []
    margins = []
    ids = []
    for packet in record["rows"]:
        raw = packet["raw_branches"]
        eligible = np.asarray(packet["model"]["finite_valid_direction"]).copy()
        discount = np.array([gamma**tick for tick in range(run["horizon_control_intervals"])], dtype=np.float32)
        actual = {}
        for arm, branch in raw.items():
            reward = np.asarray(branch["reward"])
            measured = (reward * discount).sum(axis=-1, dtype=np.float32)
            persisted = np.asarray(branch["r0_return"])
            require(np.allclose(measured, persisted, atol=2e-6, rtol=2e-6, equal_nan=True), f"R0 {arm} real discounted sum mismatch")
            eligible &= np.asarray(branch["valid"]) & np.asarray(branch["exact_restored"]) & np.isfinite(persisted)
            actual[arm] = persisted
        declared = np.asarray(packet["metrics"]["valid"]) & np.asarray(packet["metrics"]["repeat_valid"])
        equal(eligible, declared, "R0 effective exact cases")
        advantages = np.stack([actual["ascent"] - actual[opponent] for opponent in ("center", "descent", "random")], -1)
        outcomes.append(advantages[eligible])
        margins.append(np.abs(actual["repeat_center"] - actual["center"])[eligible])
        ids.extend(case["original_episode_id"] for case, valid in zip(packet["cases"], eligible, strict=True) if valid)
    unique = len(set(ids))
    require(len(ids) == unique, "Repeated R0 source episode counted more than once")
    advantages = np.concatenate(outcomes)
    noise = np.concatenate(margins)
    wins = (advantages > noise[:, None]).sum(0)
    fractions = wins / unique if unique else None
    median = percentile(advantages[:, 0], .5)
    gate = bool(unique >= 24 and median > 0 and min(fractions) >= .55)
    original = run.get("r0_gate", run.get("r0_four_step_gate"))
    equal(wins, [original["ascent_win_counts"][k] for k in ("center", "descent", "random")], "R0 real wins after repeat subtraction")
    require(unique == original["valid_distinct_source_cases"] and gate == original["passed"], "R0 formal gate differs")
    return dict(passed=gate, unique_source_episodes=unique, wins=wins.tolist(), median_ascent_minus_center=median,
                fractions=fractions.tolist() if fractions is not None else None, source_sha256=digest(path),
                evaluated_wm_sha256=run.get("evaluated_wm_sha256"), evaluated_actor_sha256=run.get("evaluated_actor_sha256"))


def state_sufficiency(root):
    report = read(root / "state_sufficiency.json")
    protocol = read(root / "protocol.json")
    file = root / "state_sufficiency_tapes.pt"
    require(digest(file) == report["evidence_sha256"] and protocol["diagnostic_only"], "Unbound state diagnostic evidence")
    packets = tensor_file(file)
    arm_names = ("baseline", "repeat", "zero_warmstart")
    arms = {}
    for name in arm_names:
        source = [p["arms"][name] for p in packets]
        arms[name] = {key: np.concatenate([np.asarray(arm[key]) for arm in source])
                      for key in ("flags", "valid", "state", "command", "warmstart", "exact_start")}
        flags = arms[name]["flags"]
        equal(prefix(flags[..., 0] & ~flags[..., 1:].any(-1)), arms[name]["valid"], f"{name} valid physical prefix")
    base, repeat, zero = (arms[name] for name in arm_names)
    require(not np.any(zero["warmstart"]), "Warmstart intervention retained a nonzero buffer")
    exact = np.concatenate([np.asarray(p["complete_before_branch"]) for p in packets])
    for arm in arms.values():
        exact &= arm["exact_start"]
    changed = np.not_equal(base["warmstart"], zero["warmstart"]).reshape(len(exact), -1).any(-1)
    held = prefix((base["command"] == repeat["command"]).all(-1) & (base["command"] == zero["command"]).all(-1))
    eligible = held & (exact & changed)[:, None]
    for arm in arms.values():
        eligible &= arm["valid"]
    noise = np.linalg.norm(objects(repeat["state"], base["state"], eligible), axis=-1)
    effect = np.linalg.norm(objects(zero["state"], base["state"], eligible), axis=-1)
    episodes = np.concatenate([np.asarray(p["episode_id"]) for p in packets])
    rows = {}
    for horizon in HORIZONS:
        t = horizon - 1
        included = eligible[:, t]
        per_field = {}
        for i, channel in enumerate(CHANNELS):
            d, e = noise[included, t, i], effect[included, t, i]
            above = e > np.maximum(5 * d, FLOORS[i])
            observed = report["horizons"][str(horizon)]["all"]
            require(int(included.sum()) == observed["eligible_cache_changes"], f"H{horizon} valid cache comparison denominator differs")
            require(int(above.sum()) == observed["channels"][channel]["beyond_training_response_floor"],
                    f"H{horizon} cache effect {channel} count differs")
            per_field[channel] = dict(effect_p95=percentile(e), repeat_p95=percentile(d), above_noise_and_training_floor=int(above.sum()),
                                      affected_episodes=len(np.unique(episodes[included][above])))
        rows[str(horizon)] = dict(cases=int(included.sum()), episodes=len(np.unique(episodes[included])), channels=per_field)
    return dict(backend=report["backend"], diagnostic_only=True, horizons=rows,
                initial_visible_restore_parity_scope="per-arm archived exact-start witness",
                units=dict(zip(CHANNELS, ("m", "rad", "m/s", "rad/s"), strict=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--pairs", type=Path, action="append", default=[])
    parser.add_argument("--arm", action="append", default=[], help="A=DIR B=DIR C=DIR D=DIR")
    parser.add_argument("--initial", type=Path, help="Exact frozen D0-14k .pt")
    parser.add_argument("--updates", type=int, nargs="+", default=(1000, 3000, 5000))
    parser.add_argument("--evaluation", type=Path, help="One common frozen physical qualification or development directory")
    parser.add_argument("--pool-gradients", type=Path, action="append", default=[],
                        help="the original and blind supplemental qualification directories for one locked WM")
    parser.add_argument("--model", action="append", default=[], help="A=prediction_file_stem etc. for optional 2x2 inference")
    parser.add_argument("--state-sufficiency", type=Path)
    parser.add_argument("--r0", type=Path, help="Standalone five-arm physical usefulness directory")
    parser.add_argument("--draws", type=int, default=400)
    parser.add_argument("--seed", type=int, default=79401)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not (args.pairs or args.arm or args.evaluation or args.state_sufficiency or args.r0 or args.pool_gradients):
        parser.error("choose at least one physical or training evidence source")
    if args.pairs and args.split_manifest is None:
        parser.error("--pairs requires its original --split-manifest")
    if args.draws < 0 or any(tick < 1 for tick in args.updates):
        parser.error("use nonnegative bootstrap replicates and positive milestones")
    result = {}
    if args.pairs:
        manifest = read(args.split_manifest)
        audited = {str(path): pair_audit(path, manifest) for path in args.pairs}
        intervals = {}
        for data in audited.values():
            begin, end = data["source_episode_bounds"]
            prior = intervals.setdefault(data["role"], [])
            require(all(end <= low or begin >= high for low, high in prior), "Physical episode reservations overlap")
            prior.append((begin, end))
        result["pair_acquisition"] = audited
    if args.arm:
        result["matched_2x2"] = matched_arms({key: Path(value) for key, value in named(args.arm).items()},
                                             args.updates, args.initial)
    if args.evaluation:
        ledger = read(args.evaluation / "qualification.json")
        if args.model:
            result["paired_2x2_contrasts"] = evaluation(args.evaluation, named(args.model), args.draws, args.seed)
        result["locked_pose"] = audit_locked_pose(args.evaluation, ledger)
        result["h4_action_gradient"] = audit_gradient(args.evaluation, ledger)
        if args.r0 is None:
            result["r0"] = audit_reward(args.evaluation / "usefulness")
    if args.r0:
        result["r0"] = audit_reward(args.r0)
        require(result["r0"] is not None, "No real R0 branch packet found")
    if args.state_sufficiency:
        result["state_sufficiency"] = state_sufficiency(args.state_sufficiency)
    if args.pool_gradients:
        result["pooled_independent_h4"] = pool_gradients(args.pool_gradients)
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(content, encoding="utf8")
    else:
        print(content, end="")


if __name__ == "__main__":
    main()
