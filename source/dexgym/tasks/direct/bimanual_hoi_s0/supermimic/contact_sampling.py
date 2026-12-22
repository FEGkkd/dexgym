"""Acquire Cube1 action responses from real, matched contact states."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

from ..mdp import ACTION_DIM
from .codec import DELTA_SLICES
from .exploration import StructuredExplorer, executed_residual
from .qualification import (
    HORIZONS, OBJECT_RESPONSE_FLOORS, _branch_signature, _directions, _full_interval,
    _measured_step, _physical_flags, _response_significant, _solved_substeps,
)
from .task_adapter import task_memory


SPLITS = ("train", "development", "qualification")
LANES = ("center", "repeat", "plus", "minus")
BRANCH_STEPS = max(HORIZONS)
SPLIT_SCHEMA = 1
MAX_BUDGET = 300_000
INITIAL_BUDGET = 100_000
EXCITATION_FLOOR = .02
EPSILON = .08
_LEFT = (*range(20), *range(40, 43), *range(46, 49))
_RIGHT = (*range(20, 40), *range(43, 46), *range(49, 52))


def _serialized(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _digest(value):
    return hashlib.sha256(_serialized(value).encode("utf-8")).hexdigest()


def _freeze_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _serialized(value)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
    except FileExistsError:
        if path.read_text(encoding="utf-8") != payload:
            raise ValueError(f"Existing immutable manifest differs at {path}")


def _legal_starts(physical, begin, end, window, excluded=()):
    starts = physical.starts.cpu()
    valid = (starts >= begin) & (starts + window < end)
    if excluded:
        valid &= ~torch.isin(starts, torch.as_tensor(excluded, dtype=starts.dtype))
    return starts[valid].unique(sorted=True)


def _validate_ranges(ranges, physical, window, excluded=()):
    if set(ranges) != set(SPLITS):
        raise ValueError("Specify train, development, and qualification reference ranges")
    normalized = {split: sorted([int(begin), int(end)] for begin, end in ranges[split]) for split in SPLITS}
    intervals = sorted((begin, end, split) for split, ranges in normalized.items() for begin, end in ranges)
    for index, (begin, end, split) in enumerate(intervals):
        if not 0 <= begin < end <= physical.num_states - 1 or (index and begin < intervals[index - 1][1]):
            raise ValueError("Contact split ranges must be disjoint in reference coordinates")
        if not len(_legal_starts(physical, begin, end, window, excluded)):
            raise ValueError(f"No qualified complete contact acquisition window in {split} range [{begin}, {end})")
    if any(not ranges for ranges in normalized.values()):
        raise ValueError("Every contact split needs a legal reference range")
    return normalized


def freeze_contact_manifest(physical, path, *, seed=49, reference_ranges=None, rollout_steps=24,
                            capture_stride=4, episodes_per_split=4096, excluded_anchor_frames=(),
                            exclusion_source=None):
    """Register original episodes and disjoint half-open reference ranges before any solves."""
    if not 1 <= capture_stride <= rollout_steps or episodes_per_split < 1:
        raise ValueError("Require positive acquisition, capture-stride and episode registration")
    window = rollout_steps + BRANCH_STEPS
    if window >= physical.config.horizon:
        raise ValueError("Contact acquisition and branching must fit within one uninterrupted episode")
    if reference_ranges is None:
        first = int(physical.starts.min())
        end = min(physical.num_states - 1, int(physical.starts.max()) + 1 + window)
        bounds = [first + (end - first) * index // 6 for index in range(7)]
        order = ("train", "development", "train", "qualification", "train", "train")
        reference_ranges = {name: [] for name in SPLITS}
        for index, split in enumerate(order):
            reference_ranges[split].append((bounds[index], bounds[index + 1]))
    excluded = sorted(set(excluded_anchor_frames))
    if any(type(frame) is not int or not 0 <= frame < physical.num_states for frame in excluded):
        raise ValueError("Historical anchor exclusions must be integer reference frame IDs")
    if excluded and not exclusion_source:
        raise ValueError("Record the source of historical anchor exclusions")
    ranges = _validate_ranges(reference_ranges, physical, window, excluded)
    result = dict(schema=SPLIT_SCHEMA, seed=seed, reference_sha256=physical.reference.sha256,
                  reference_states=physical.num_states, physical_horizon=physical.config.horizon,
                  rollout_steps=rollout_steps, capture_stride=capture_stride, branch_steps=BRANCH_STEPS,
                  epsilon=EPSILON, excitation_floor=EXCITATION_FLOOR,
                  strong_rotation_quotas=dict(train=100, development=24, qualification=24), splits={})
    if excluded:
        result["anchor_exclusions"] = dict(frames=excluded, source=exclusion_source,
                                            applies_to=["episode_reset_frame", "sampled_candidate_cursor"])
    for index, split in enumerate(SPLITS):
        generator = torch.Generator().manual_seed(seed + 128 * (index + 1))
        blocks = [_legal_starts(physical, begin, end, window, excluded) for begin, end in ranges[split]]
        frames = torch.empty(episodes_per_split, dtype=torch.long)
        for block, starts in enumerate(blocks):
            selected = frames[block::len(blocks)]
            selected[:] = starts[torch.randint(len(starts), selected.shape, generator=generator)]
        # An original episode belongs to one split even when its source
        # frame is reused for a different within-split behavior rollout.
        result["splits"][split] = dict(reference_ranges=ranges[split],
                                      original_episode_id_start=(index + 1) * 1_000_000_000,
                                      episode_start_frames=frames.tolist())
    _freeze_json(path, result)
    return result


def _check_manifest(physical, manifest):
    expected = (SPLIT_SCHEMA, physical.reference.sha256, physical.num_states, physical.config.horizon,
                BRANCH_STEPS, EPSILON, EXCITATION_FLOOR)
    actual = tuple(manifest[name] for name in ("schema", "reference_sha256", "reference_states",
                                             "physical_horizon", "branch_steps", "epsilon", "excitation_floor"))
    if actual != expected:
        raise ValueError("Frozen contact manifest does not match the current environment or probe")
    window = manifest["rollout_steps"] + BRANCH_STEPS
    excluded = manifest.get("anchor_exclusions", {}).get("frames", [])
    ranges = _validate_ranges({split: row["reference_ranges"] for split, row in manifest["splits"].items()},
                              physical, window, excluded)
    used = []
    for split, row in manifest["splits"].items():
        frames = set(row["episode_start_frames"])
        legal = {int(frame) for begin, end in ranges[split]
                 for frame in _legal_starts(physical, begin, end, window, excluded)}
        base = row["original_episode_id_start"]
        end = base + len(row["episode_start_frames"])
        if not frames or not frames <= legal or any(base < right and left < end for left, right in used):
            raise ValueError(f"Frozen contact manifest has invalid frames or overlapping original episode IDs in {split}")
        used.append((base, end))


def _cpu(data):
    if torch.is_tensor(data):
        return data.detach().cpu()
    if isinstance(data, dict):
        return {name: _cpu(value) for name, value in data.items()}
    if isinstance(data, list):
        return [_cpu(value) for value in data]
    if isinstance(data, tuple):
        return tuple(_cpu(value) for value in data)
    return data


def _store(path, data):
    with path.open("xb") as stream:
        torch.save(_cpu(data), stream)


def _loaded_hands(step):
    return (step.contacts.fraction > 0).any(-1)


def _acquire(engine, physical, teacher, original_ids, reset_frames, behavior, explorer, manifest, target,
             wrench_tap=None, capture_unloaded=False):
    from .physical_snapshot import capture_snapshot, snapshot_payload

    obs = physical.reset(frames=reset_frames)
    alive = torch.ones_like(original_ids, dtype=torch.bool)
    groups, trace, wrench_tables = [], [], []
    excluded = torch.as_tensor(manifest.get("anchor_exclusions", {}).get("frames", []),
                               dtype=torch.long, device=physical.device)
    clock = torch.zeros(2, dtype=torch.long, device=physical.device)
    for tick in range(1, manifest["rollout_steps"] + 1):
        proposal = teacher(obs)
        structured = explorer(proposal, original_ids)
        action = torch.where(behavior[:, None], structured, proposal)
        capture_tick = tick % manifest["capture_stride"] == 0
        wrench = None
        if capture_tick and wrench_tap is not None:
            step, elapsed, wrench = wrench_tap.measure(action)
        else:
            step, elapsed = _measured_step(physical, action)
        full = _full_interval(elapsed)
        flags = _physical_flags(step, full)
        alive &= flags[:, 0] & ~flags[:, 1:].any(-1)
        clock += torch.stack((full.sum(), _solved_substeps(physical, elapsed)))
        loaded = _loaded_hands(step)
        trace.append(dict(alive=alive.clone(), contact_fraction=step.contacts.fraction,
                          contact_peak_normal_force=step.contacts.peak_normal_force,
                          flags=flags, raw_action=action, issued_command=engine.task.commands.encode(step.action.issued),
                          elapsed_seconds=elapsed))
        if capture_tick:
            # Preserve all valid, loaded worlds. Scheduling later favors
            # right-hand regimes without discarding left-only evidence.
            eligible = alive.clone() if capture_unloaded else alive & loaded.any(-1)
            if excluded.numel():
                eligible &= ~torch.isin(physical.progress.cursor, excluded)
            rows = eligible.nonzero().flatten()
            if rows.numel():
                snapshot = capture_snapshot(physical, rows)
                raw = dict(original_episode_id=original_ids[rows], source_world=rows,
                           reset_frame=reset_frames[rows], reference_cursor=physical.progress.cursor[rows],
                           acquisition_control=torch.full_like(rows, tick), behavior=behavior[rows],
                           contact_fraction=step.contacts.fraction[rows],
                           contact_peak_normal_force=step.contacts.peak_normal_force[rows])
                snapshot_id = f"{target.stem}-{tick:03d}"
                _store(target.parent / f"{snapshot_id}-snapshot.pt", dict(candidate=raw, snapshot=snapshot_payload(snapshot)))
                if wrench is not None:
                    from .contact_wrench import select_wrench_candidates

                    selected = _cpu(select_wrench_candidates(wrench, rows))
                    _store(target.parent / f"{snapshot_id}-wrench.pt", selected)
                    wrench_tables.append(selected["contacts"])
                groups.append((snapshot_id, snapshot, raw))
        # TrackingEnv auto-resets rejected worlds. Rebind those filler lanes to
        # their registered starts before the next solve, regardless of reason.
        done = step.transition.done
        obs = physical.reset(frames=reset_frames, mask=done) if bool(done.any()) else step.observation
    _store(target, dict(original_episode_id=original_ids, reset_frame=reset_frames, is_structured=behavior,
                        trace={name: torch.stack([row[name] for row in trace]) for name in trace[0]}))
    return groups, clock, wrench_tables


def _hands(x):
    return torch.stack((x[..., list(_LEFT)].abs().amax(-1), x[..., list(_RIGHT)].abs().amax(-1)), -1)


def _inset(proposal):
    bounded = proposal.clamp(-.7, .7)
    wrist = bounded[:, 40:].unflatten(-1, (4, 3))
    wrist = wrist * (.80 / wrist.norm(dim=-1, keepdim=True).clamp_min(.80))
    return torch.cat((bounded[:, :40], wrist.flatten(1)), dim=-1)


def _solve_branch(engine, physical, actions, probe_lanes, fallback_frames, substeps=None):
    task = engine.task
    trace = []
    clock = torch.zeros(2, dtype=torch.long, device=physical.device)
    for action in actions:
        previous = physical.history
        if substeps is None:
            step, elapsed = _measured_step(physical, action)
        else:
            with substeps.capture():
                step, elapsed = _measured_step(physical, action)
        full = _full_interval(elapsed)
        issued = task.commands.encode(step.action.issued)
        clock += torch.stack((full.sum(), _solved_substeps(physical, elapsed)))
        # Retain physics before automatic reset, including failed intervals.
        row = dict(
            state=task.codec.encode(step.state), raw_action=action, bounded_action=step.action.bounded_action,
            requested_command=task.commands.encode(step.action.requested), issued_command=issued,
            normalized_issued_residual=executed_residual(issued, step.goal.finger_command, step.goal.wrist_pose,
                                                        physical.config.action),
            flags=_physical_flags(step, full), contact_fraction=step.contacts.fraction,
            contact_peak_normal_force=step.contacts.peak_normal_force,
            penetration_m=torch.stack((step.contacts.object_penetration, step.contacts.self_penetration,
                                       step.contacts.cross_penetration), -1),
            controller_signature=_branch_signature(step, action, physical.lower, physical.upper, previous,
                                                   physical.config.action),
            reward=torch.stack((step.reward.total, step.reward.object_tracking, step.reward.hand_tracking,
                                step.reward.regularization), -1),
            reference_cursor=step.transition.progress.cursor, terminated=step.transition.terminated,
            truncated=step.transition.truncated, failure=step.transition.failure, elapsed_seconds=elapsed,
        )
        if substeps is not None:
            record = substeps.result()
            row.update(substep_hand_wrench_world=record.hand_wrench_world, substep_wrench_valid=record.valid,
                       substep_contact_mode=record.contact_mode.to(torch.uint8),
                       substep_other_wrench_world=record.other_wrench_world,
                       hand_linear_impulse=record.interval_hand_impulse_world[..., :3],
                       hand_angular_impulse=record.interval_hand_impulse_world[..., 3:])
        trace.append({name: value[probe_lanes] for name, value in row.items()})
        if bool(step.transition.done.any()):
            physical.reset(frames=fallback_frames, mask=step.transition.done)
    return {name: torch.stack([row[name] for row in trace], 1) for name in trace[0]}, clock


def _score(task, trace, directions, exact):
    flags = trace["flags"]
    valid = _cumulative((flags[..., 0] & ~flags[..., 1:].any(-1)).all(-1))
    regions = trace["contact_fraction"] > 0
    contact_mode = _cumulative((regions == regions[:, :, :1]).flatten(2).all(-1))
    signature = trace["controller_signature"]
    same_branch = (signature == signature[:, :, :1]).flatten(2).all(-1)
    cmd = trace["normalized_issued_residual"]
    positive, negative = cmd[:, :, 2] - cmd[:, :, 0], cmd[:, :, 3] - cmd[:, :, 0]
    curvature_ok = (positive + negative).norm(dim=-1) <= .25 * (positive - negative).norm(dim=-1) + 1e-5
    same_controller = _cumulative(same_branch & curvature_ok)
    excited = _hands((positive[:, 0] - negative[:, 0]) * .5)
    expected_hand = _hands(directions) > 0
    measured_hand = excited >= EXCITATION_FLOOR
    excitation = (expected_hand == measured_hand).all(-1) & expected_hand.any(-1)
    ticks = [horizon - 1 for horizon in HORIZONS]
    endpoints = trace["state"][:, ticks]
    plus_minus = task.codec.difference(endpoints[:, :, 3], endpoints[:, :, 2])
    repeat = task.codec.difference(endpoints[:, :, 0], endpoints[:, :, 1])
    finite = torch.isfinite(plus_minus).all(-1) & torch.isfinite(repeat).all(-1)
    physical_support = torch.stack([
        _response_significant(.5 * plus_minus[..., DELTA_SLICES[name]], repeat[..., DELTA_SLICES[name]], floor)
        for name, floor in OBJECT_RESPONSE_FLOORS.items()
    ], -1)
    eligible = exact[:, None] & valid[:, ticks] & excitation[:, None] & finite
    strong = eligible[..., None] & physical_support
    smooth_strong = strong & same_controller[:, ticks, None] & contact_mode[:, ticks, None]
    return dict(expected_hand=expected_hand, actual_excited_hand=measured_hand, actual_excitation=excited,
                continuous_valid=valid, unchanged_contact_regions=contact_mode, stable_controller=same_controller,
                plus_minus_state_delta=plus_minus, center_repeat_state_delta=repeat, strong_response=strong,
                smooth_strong_response=smooth_strong)


def _cumulative(condition):
    return condition.long().cummin(dim=1).values.bool()


def _pulse_actions(physical, center, directions, probe_lanes, *, parallel=True, epsilon=EPSILON):
    n = physical.num_envs
    raw = center[0].expand(n, ACTION_DIM).clone()
    if parallel:
        raw[probe_lanes] = center[:, None]
        pulse = raw.clone()
        pulse[probe_lanes[:, 2]] += epsilon * directions
        pulse[probe_lanes[:, 3]] -= epsilon * directions
        return [(pulse, *(raw for _ in range(BRANCH_STEPS - 1)))]
    raw[probe_lanes] = center
    actions = []
    for sign in (0., 0., 1., -1.):
        pulse = raw.clone()
        pulse[probe_lanes] += sign * epsilon * directions
        actions.append((pulse, *(raw for _ in range(BRANCH_STEPS - 1))))
    return actions


def _initial(engine, physical, obs, probe_lanes):
    task = engine.task
    memory = {name: value[probe_lanes] for name, value in task_memory(physical.progress, physical.history).items()}
    return dict(state=task.codec.encode(physical._state)[probe_lanes], memory=memory,
                auxiliary=task.auxiliary(memory), observation=obs[probe_lanes])


def _probe_parallel(engine, physical, teacher, snapshot, source_rows, reset_frames, directions, substeps=None,
                    *, epsilon=EPSILON):
    from .physical_snapshot import capture_snapshot, compare_snapshots, restore_snapshot, snapshot_payload

    worlds = torch.arange(physical.num_envs, device=physical.device)
    lanes = worlds[:len(source_rows) * 4].reshape(-1, 4)
    rows = source_rows.repeat_interleave(4)
    padded_rows = torch.cat((rows, rows[:1].expand(len(worlds) - len(rows))))
    obs = restore_snapshot(physical, snapshot, worlds, source_rows=padded_rows)
    restored = capture_snapshot(physical, lanes.flatten())
    comparison = compare_snapshots(snapshot, restored, expected_rows=rows)
    exact = comparison.exact.to(physical.device).reshape(-1, 4)
    initial = _initial(engine, physical, obs, lanes)
    center = _inset(teacher(obs[lanes[:, 0]]))
    fallback = reset_frames[padded_rows]
    (actions,) = _pulse_actions(physical, center, directions, lanes, epsilon=epsilon)
    trace, clock = _solve_branch(engine, physical, actions, lanes, fallback, substeps)
    raw = dict(initial=initial, restored_snapshot=snapshot_payload(restored), solver_match=exact,
               solver_match_fields={name: mask.reshape(-1, 4) for name, mask in comparison.fields.items()},
               center_action=center, trace=trace, scores=_score(engine.task, trace, directions, exact.all(-1)))
    return raw, clock


def _probe_same_world(engine, physical, snapshot, source_rows, source_worlds, reset_frames, directions, center,
                      substeps=None):
    from .physical_snapshot import capture_snapshot, compare_snapshots, restore_snapshot, snapshot_payload

    lanes = source_worlds[source_rows]
    fallback = reset_frames[source_rows[0]].expand(physical.num_envs).clone()
    fallback[lanes] = reset_frames[source_rows]
    actions = _pulse_actions(physical, center, directions, lanes, parallel=False)
    traces, initials, snapshots, matches, fields = [], [], {}, [], {}
    total = torch.zeros(2, dtype=torch.long, device=physical.device)
    for lane_name, branch_actions in zip(LANES, actions, strict=True):
        physical.reset(frames=fallback)
        obs = restore_snapshot(physical, snapshot, lanes, source_rows=source_rows)
        restored = capture_snapshot(physical, lanes)
        comparison = compare_snapshots(snapshot, restored, expected_rows=source_rows)
        initials.append(_initial(engine, physical, obs, lanes))
        snapshots[lane_name] = snapshot_payload(restored)
        matches.append(comparison.exact.to(physical.device))
        for name, mask in comparison.fields.items():
            fields.setdefault(name, []).append(mask)
        trace, clock = _solve_branch(engine, physical, branch_actions, lanes, fallback, substeps)
        traces.append(trace)
        total += clock
    trace = {name: torch.stack([row[name] for row in traces], 2) for name in traces[0]}
    initial = {name: torch.stack([row[name] for row in initials], 1) for name in ("state", "auxiliary", "observation")}
    initial["memory"] = {name: torch.stack([row["memory"][name] for row in initials], 1)
                         for name in initials[0]["memory"]}
    exact = torch.stack(matches, -1)
    return dict(initial=initial, restored_snapshots=snapshots, solver_match=exact,
                solver_match_fields={name: torch.stack(rows, -1) for name, rows in fields.items()},
                center_action=center, trace=trace, scores=_score(engine.task, trace, directions, exact.all(-1))), total


def _schedule(groups, direction_vectors, quartet_capacity):
    # Start with wrist signals before sparser individual finger channels.
    support = _hands(direction_vectors).gt(0).cpu().tolist()
    ordered = [*range(46, 52), *range(40, 46), *range(52, len(support)), *range(40)]
    right = [idx for idx in ordered if support[idx] == [False, True]]
    left = [idx for idx in ordered if support[idx] == [True, False]]
    both = [idx for idx in ordered if support[idx] == [True, True]]
    rank = [idx for group in zip(right, left, strict=True) for idx in group]
    rank = [*rank[:20], *both, *rank[20:]]
    # Try homologous right-arm actuations early across measured right-loaded
    # candidates. Spread source episodes and directions over successive sweeps.
    groups = sorted(groups, key=lambda group: -int((group[2]["contact_fraction"][:, 1] > 0).any(-1).sum()))
    order = torch.as_tensor(rank, device=direction_vectors.device)
    for sweep in range(len(rank)):
        cursor = 0
        for group in groups:
            rows = torch.arange(len(group[2]["source_world"]), device=direction_vectors.device)
            for selected in rows.split(quartet_capacity):
                if not selected.numel():
                    continue
                offset = torch.arange(len(selected), device=direction_vectors.device)
                base = (offset + cursor).remainder(min(8, len(rank)))
                planned = order[(base + sweep) % len(rank)]
                yield group, selected, planned
                cursor += len(selected)


def _record(collected, packet, counts, response_counts):
    scores = packet["scores"]
    smooth = scores["smooth_strong_response"]
    strong = scores["strong_response"]
    excited = scores["expected_hand"] & scores["actual_excited_hand"]
    unilateral = (scores["expected_hand"].sum(-1) == 1) & (scores["actual_excited_hand"].sum(-1) == 1)
    loaded = (packet["candidate"]["contact_fraction"] > 0).any(-1)
    counts += torch.stack((excited.sum(0), (excited & unilateral[:, None]).sum(0),
                          (excited & unilateral[:, None] & loaded).sum(0),
                          (excited & unilateral[:, None] & strong[..., 1].any(-1, keepdim=True)).sum(0),
                          (excited & unilateral[:, None] & smooth[..., 1].any(-1, keepdim=True)).sum(0)))
    response_counts += torch.stack((strong.sum(0), smooth.sum(0)))
    keep = smooth.any(dim=(1, 2))
    initial, trace = packet["initial"], packet["trace"]
    collected.append((initial["state"][keep, 0], initial["auxiliary"][keep, 0],
                      trace["issued_command"][keep, :, 2:], scores["plus_minus_state_delta"][keep], smooth[keep]))


@torch.no_grad()
def collect_contact_pairs(engine, physical, manifest, *, split, output, teacher=None, budget=INITIAL_BUDGET,
                          seed=None, extension=False, episode_offset=0, previous_report=None,
                          capture_contact_wrenches=False, substep_collector=None, direction_schedule=None,
                          capture_unloaded=False, amplitude_packets=0):
    """Collect matched controls and immutable raw artifacts from one registered split."""
    if split not in SPLITS or not isinstance(budget, int) or not 0 < budget <= MAX_BUDGET:
        raise ValueError("Unknown contact split or invalid physical control budget")
    if type(amplitude_packets) is not int or amplitude_packets < 0:
        raise ValueError("Amplitude probe packet count must be a nonnegative integer")
    if physical is engine.task.physical or physical.device != engine.device or physical.num_envs < 4:
        raise ValueError("Use a separate same-device simulator with at least four probe worlds")
    _check_manifest(physical, manifest)
    manifest_hash = _digest(manifest)
    previous_controls = 0
    if extension:
        if (split != "train" or previous_report is None or previous_report["split"] != "train"
                or previous_report["manifest_sha256"] != manifest_hash
                or all(previous_report["strong_rotation_quota_met"])
                or episode_offset < previous_report["original_episode_end_offset"]):
            raise ValueError("Training extension requires a same-manifest rotation coverage miss and new episodes")
        previous_controls = previous_report["cumulative_attempted_controls"]
    elif budget > INITIAL_BUDGET or previous_report is not None:
        raise ValueError("A first contact acquisition may use at most 100k physical controls")
    if previous_controls + budget > MAX_BUDGET:
        raise ValueError("Cumulative contact sampling would exceed the 300k physical control budget")
    if seed is None:
        seed = manifest["seed"] + SPLITS.index(split) * 128 + episode_offset
    started = perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    teacher_is_explicit = teacher is not None
    teacher = engine.actor if teacher is None else teacher
    n = physical.num_envs
    warm_cost = n * manifest["rollout_steps"]
    packet_cost = n * BRANCH_STEPS
    if budget < warm_cost + packet_cost:
        raise ValueError("Physical budget cannot fund one acquisition and matched probe")
    rounds = min(8, max(1, int(.16 * budget) // warm_cost))
    registered = manifest["splits"][split]
    end = episode_offset + rounds * n
    if episode_offset < 0 or end > len(registered["episode_start_frames"]):
        raise ValueError("Acquisition exceeds this split's registered original episodes")
    method = dict(schema=1, split=split, split_manifest_sha256=manifest_hash, seed=seed,
                  budget=budget, extension=extension, earlier_attempted_controls=previous_controls,
                  previous_report_sha256=_digest(previous_report) if extension else None,
                  episode_offset=episode_offset, num_envs=n,
                  registered_acquisition_rounds=rounds, epsilon=EPSILON, pulse_duration_controls=1,
                  horizon_order=HORIZONS, lane_order=LANES, response_channel_order=("position", "rotation"),
                  behavior_order=("teacher_policy", "structured"), explicit_teacher=teacher_is_explicit,
                  physical_flags=("full", "done", "overflow", "command_infeasible", "numerical_failure"),
                  reward_columns=("total", "object_tracking", "hand_tracking", "regularization"),
                  penetration_columns=("hand_object", "self", "cross_hand"),
                  saved_states="pre-reset, world-frame codec; snapshot tensors contain solver warmstarts",
                  independent_qualified=False)
    if "anchor_exclusions" in manifest:
        method["anchor_exclusions"] = manifest["anchor_exclusions"]
    if direction_schedule is not None:
        method["direction_schedule"] = direction_schedule.__name__
    if capture_unloaded:
        method["candidate_capture"] = "all active exact-state candidates, including currently unloaded hands"
    if amplitude_packets:
        method["alternate_amplitude"] = dict(epsilon=EPSILON / 2, maximum_packets=amplitude_packets,
                                             used_as_independent_case=False)
    wrench_tap = None
    if capture_contact_wrenches:
        from .contact_wrench import LastWarpSubstepWrench

        wrench_tap = LastWarpSubstepWrench(physical)
        method["candidate_wrench_capture"] = wrench_tap.describe()
    if substep_collector is not None:
        method["branch_substep_wrenches"] = substep_collector.describe()
    _freeze_json(output / "registration.json", method)
    explorer = StructuredExplorer(n, physical.device, seed=seed, proportions=(0., 0., 1., 0.))
    frames = torch.as_tensor(registered["episode_start_frames"][episode_offset:end],
                             dtype=torch.long, device=physical.device)
    original = torch.arange(episode_offset, end, device=physical.device) + registered["original_episode_id_start"]
    episode_index = original - registered["original_episode_id_start"]
    behavior = (episode_index // len(registered["reference_ranges"]) % 2).bool()
    groups, collected, wrench_tables = [], [], []
    acquisition = torch.zeros(2, dtype=torch.long, device=physical.device)
    for idx, (ids, start, structured) in enumerate(zip(original.split(n), frames.split(n), behavior.split(n), strict=True)):
        captures, clock, wrenches = _acquire(
            engine, physical, teacher, ids, start, structured, explorer, manifest,
            output / f"acquisition-{idx:03d}.pt", wrench_tap=wrench_tap, capture_unloaded=capture_unloaded)
        _freeze_json(output / f"acquisition-{idx:03d}.json",
                     dict(attempted_controls=warm_cost, completed_controls=int(clock[0]),
                          physical_solver_substeps=int(clock[1]), snapshot_groups=len(captures)))
        groups.extend(captures)
        acquisition += clock
        wrench_tables.extend(wrenches)
    attempted = rounds * warm_cost
    completed = torch.zeros_like(acquisition)
    vectors, names = _directions(physical.device)
    _freeze_json(output / "directions.json", names)
    counts = torch.zeros((5, 2), dtype=torch.long, device=physical.device)
    response = torch.zeros((2, len(HORIZONS), 2), dtype=torch.long, device=physical.device)
    packets = probes = 0
    audited = False
    amplitude_checks = 0
    schedule = _schedule if direction_schedule is None else direction_schedule
    for group, rows, chosen in schedule(groups, vectors, n // 4):
        if attempted + packet_cost > budget:
            break
        snapshot_id, snapshot, candidate = group
        directions = vectors[chosen]
        packet, cost = _probe_parallel(engine, physical, teacher, snapshot, rows, candidate["reset_frame"], directions,
                                       substep_collector)
        attempted += packet_cost
        completed += cost
        packet.update(candidate={name: value[rows] for name, value in candidate.items()},
                      source_snapshot_rows=rows, directions=directions, direction_id=chosen)
        _record(collected, packet, counts, response)
        _store(output / f"branches-{packets:04d}.pt", packet)
        _freeze_json(output / f"branches-{packets:04d}.json",
                     dict(source_snapshot_id=snapshot_id, attempted_controls=packet_cost,
                          completed_controls=int(cost[0]), physical_solver_substeps=int(cost[1])))
        probes += len(rows)
        packets += 1
        repeats = packet["scores"]["center_repeat_state_delta"]
        noisy_center = any(bool((repeats[..., DELTA_SLICES[name]].norm(dim=-1) > floor / 5).any())
                           for name, floor in OBJECT_RESPONSE_FLOORS.items())
        if not audited and attempted + 4 * packet_cost <= budget and (noisy_center or not bool(packet["solver_match"].all())):
            audit, cost = _probe_same_world(engine, physical, snapshot, rows, candidate["source_world"],
                                           candidate["reset_frame"], directions, packet["center_action"],
                                           substep_collector)
            attempted += 4 * packet_cost
            completed += cost
            audit.update(candidate=packet["candidate"], source_snapshot_rows=rows, directions=directions,
                         direction_id=chosen)
            _store(output / "same-world-audit.pt", audit)
            _freeze_json(output / "same-world-audit.json",
                         dict(parent_packet=packets - 1, source_snapshot_id=snapshot_id, noise_trigger=noisy_center,
                              attempted_physical_controls=4 * packet_cost,
                              completed_physical_controls=int(cost[0]), physical_solver_substeps=int(cost[1]),
                              used_for_training=False))
            audited = True
        if (amplitude_checks < amplitude_packets and attempted + packet_cost <= budget
                and bool(packet["scores"]["smooth_strong_response"][:, HORIZONS.index(4)].any())):
            alternate, cost = _probe_parallel(engine, physical, teacher, snapshot, rows, candidate["reset_frame"],
                                              directions, substep_collector, epsilon=EPSILON / 2)
            alternate.update(candidate=packet["candidate"], source_snapshot_rows=rows, directions=directions,
                             direction_id=chosen, epsilon=EPSILON / 2)
            _store(output / f"amplitude-{packets - 1:04d}.pt", alternate)
            _freeze_json(output / f"amplitude-{packets - 1:04d}.json",
                         dict(source_snapshot_id=snapshot_id, parent_packet=packets - 1,
                              attempted_controls=packet_cost, completed_controls=int(cost[0]),
                              physical_solver_substeps=int(cost[1]), used_for_training=False))
            attempted += packet_cost
            completed += cost
            amplitude_checks += 1
    task = engine.task
    if collected:
        data = tuple(torch.cat(items) for items in zip(*collected, strict=True))
    else:
        state = task.codec.encode(physical._state)
        auxiliary = task.auxiliary(task_memory(physical.progress, physical.history))
        data = (state[:0], auxiliary[:0], state.new_empty((0, BRANCH_STEPS, 2, task.commands.command_dim)),
                state.new_empty((0, len(HORIZONS), task.codec.delta_dim)),
                torch.empty((0, len(HORIZONS), 2), dtype=torch.bool, device=physical.device))
    if len(data[0]) and split == "train":
        _store(output / "pairs.pt", dict(x0=data[0], auxiliary=data[1], commands=data[2], state_delta=data[3],
                                         strong=data[4]))
    count_names = ("actuated", "unilateral_actuated", "unilateral_actuated_with_initial_contact",
                   "unilateral_strong_rotation", "unilateral_smooth_strong_rotation")
    grouped = dict(zip(count_names, counts.tolist(), strict=True))
    quota = manifest["strong_rotation_quotas"][split]
    elapsed = perf_counter() - started
    report = dict(split=split, manifest_sha256=method["split_manifest_sha256"], hand_order=("left", "right"),
                  source_candidate_states=sum(len(group[2]["source_world"]) for group in groups),
                  matched_probe_cases=probes, probe_packets=packets, support_by_hand=grouped,
                  strong_rotation_per_hand_quota=quota,
                  strong_rotation_quota_met=[value >= quota for value in grouped["unilateral_strong_rotation"]],
                  smooth_rotation_quota_met=[value >= quota for value in grouped["unilateral_smooth_strong_rotation"]],
                  strong_by_horizon_and_channel=response[0].tolist(), smooth_by_horizon_and_channel=response[1].tolist(),
                  smooth_pair_rows=len(data[0]), attempted_controls=attempted,
                  cumulative_attempted_controls=previous_controls + attempted, original_episode_end_offset=end,
                  acquisition_attempted_controls=rounds * warm_cost, completed_controls=int((acquisition + completed)[0]),
                  physical_solver_substeps=int((acquisition + completed)[1]), same_world_audit=audited,
                  seconds=elapsed, attempted_controls_per_second=attempted / elapsed,
                  passes_action_gradient_gate=False)
    if amplitude_packets:
        report["alternate_amplitude_packets"] = amplitude_checks
        report["alternate_amplitude_attempted_controls"] = amplitude_checks * packet_cost
    if wrench_tap is not None:
        from .contact_wrench import summarize_wrench_groups

        wrench_report = dict(semantics=wrench_tap.describe(), candidate_snapshot_groups=len(wrench_tables),
                             groups=summarize_wrench_groups(wrench_tables))
        _freeze_json(output / "candidate_wrench_summary.json", wrench_report)
        report["candidate_wrench_capture"] = dict(available=wrench_tap.reason is None,
                                                  snapshot_groups=len(wrench_tables),
                                                  report_file="candidate_wrench_summary.json")
    _freeze_json(output / "collection_report.json", report)
    return data, report
