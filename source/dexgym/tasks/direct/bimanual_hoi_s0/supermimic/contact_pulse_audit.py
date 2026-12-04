"""Read-only development audit of local Cube1 action-pulse scales and durations."""

from itertools import cycle
from pathlib import Path
from time import perf_counter

import torch

from ..mdp import orientation_error
from ..physics.wrist_control import SUBSTEPS
from .codec import DELTA_SLICES
from .contact_sampling import _check_manifest, _cpu, _cumulative, _digest, _freeze_json, _inset, _solve_branch, _store
from .contact_usefulness import _hydrate, _load, _read_json, _sha
from .physical_snapshot import _restore_warp_workspace, _warp_workspace, capture_snapshot, compare_snapshots, restore_snapshot
from .qualification import OBJECT_RESPONSE_FLOORS, _directions, _response_significant
from .task_adapter import physics_context


HORIZON = 4
SPLIT = "development"
SETTINGS = ((.025, 1), (.05, 1), (.08, 1), (.10, 1), (.05, 2), (.05, 4))
ANCHOR_SETTING = (.05, 1)
ARM_COUNT = 2 + 2 * len(SETTINGS)
MAX_SOURCES = 16
MAX_BUDGET = 8_000
ACTIVE_SET_DESCRIPTION = "unordered unique geom pairs with a last-substep solver constraint, grouped by contact dimension"


def _setting_name(epsilon, duration):
    return f"epsilon_{epsilon:.3f}_pulse_{duration}"


def _locations(directory, manifest, seed, limit):
    registration = _read_json(directory / "registration.json")
    receipt = _read_json(directory / "collection_report.json")
    digest = _digest(manifest)
    if (registration["split"], registration["split_manifest_sha256"], receipt["split"], receipt["manifest_sha256"]) != (
        SPLIT, digest, SPLIT, digest,
    ):
        raise ValueError("Pulse audit requires the registered development collection and its manifest")
    split = manifest["splits"][SPLIT]
    begin, end = registration["episode_offset"], receipt["original_episode_end_offset"]
    starts = split["episode_start_frames"]
    if not 0 <= begin < end <= len(starts):
        raise ValueError("Invalid development episode range")
    excluded = set(manifest.get("anchor_exclusions", {}).get("frames", ()))
    by_id, seen = {}, 0
    for path in sorted(directory.glob("acquisition-*-snapshot.pt")):
        record = _load(path)
        candidate, snapshot = record["candidate"], record["snapshot"]
        ids, worlds, reset, cursor, tick = (candidate[key].tolist() for key in (
            "original_episode_id", "source_world", "reset_frame", "reference_cursor", "acquisition_control",
        ))
        contact = candidate["contact_fraction"]
        if (snapshot["backend"] != "cuda" or worlds != snapshot["world_indices"].tolist()
                or cursor != snapshot["fields"]["progress.cursor"].tolist()
                or tick != snapshot["fields"]["progress.steps"].tolist()
                or contact.shape != (len(ids), 2, 6) or not torch.isfinite(contact).all()):
            raise ValueError(f"Snapshot and acquisition witness disagree in {path.name}")
        for i, (identity, lane, anchor, frame, age) in enumerate(zip(ids, worlds, reset, cursor, tick, strict=True)):
            offset = identity - split["original_episode_id_start"]
            valid_range = any(lo <= anchor <= frame and frame + HORIZON < hi for lo, hi in split["reference_ranges"])
            loaded = (contact[i] > 0).any(-1).tolist()
            if (not begin <= offset < end or anchor != starts[offset] or anchor + age != frame
                    or lane != (offset - begin) % registration["num_envs"] or not valid_range
                    or anchor in excluded or frame in excluded or not any(loaded)
                    or not 0 < age <= manifest["rollout_steps"] or age % manifest["capture_stride"]):
                raise ValueError(f"Snapshot row is outside its development episode: {path.name}/{i}")
            seen += 1
            by_id.setdefault(identity, dict(path=path, row=i, original_episode_id=identity, source_world=lane,
                                             reset_frame=anchor, reference_cursor=frame, acquisition_control=age,
                                             loaded_hands=loaded))
    if not by_id or seen != receipt["source_candidate_states"]:
        raise ValueError("Development snapshots do not match the collection receipt")
    groups = {(True, False): [], (False, True): [], (True, True): []}
    order = sorted(by_id, key=lambda episode: _digest([seed, episode]), reverse=True)
    for identity in order:
        case = by_id[identity]
        groups[tuple(case["loaded_hands"])].append(case)
    chosen = []
    for hands in cycle(groups):
        if groups[hands]:
            chosen.append(groups[hands].pop())
        if len(chosen) >= min(limit, len(by_id)):
            break
    return chosen, len(by_id), seen


def _directions_for_cases(locations, device):
    templates, labels = _directions(device)
    name_to_id = {metadata["name"]: index for index, metadata in enumerate(labels)}
    banks = ((46, 47, 48, name_to_id["left_multi_finger"]), (49, 50, 51, name_to_id["right_multi_finger"]))
    counts = [0, 0]
    direction_ids = []
    for case in locations:
        left, right = case["loaded_hands"]
        hand = int(right and (not left or counts[1] < counts[0]))
        bank = banks[hand]
        direction_ids.append(bank[counts[hand] % len(bank)])
        counts[hand] += 1
    return templates[direction_ids], [labels[index] for index in direction_ids]


def _trace_branch(engine, probe, snapshot, template, workspace, source_rows, center, direction, scale, duration):
    _restore_warp_workspace(probe.batch, workspace)
    restore_snapshot(probe, template)
    lanes = torch.arange(len(center), device=probe.device)
    all_lanes = torch.arange(probe.num_envs, device=probe.device)
    restore_snapshot(probe, snapshot, all_lanes, source_rows=source_rows)
    matched = compare_snapshots(snapshot, capture_snapshot(probe, lanes), expected_rows=lanes)
    raw = [center + scale * direction if tick < duration else center for tick in range(HORIZON)]
    actions = tuple(action[source_rows] for action in raw)
    fallback = snapshot.fields["progress.cursor"] - snapshot.fields["progress.steps"]

    batch = probe.batch
    reduce_contacts = batch._contacts
    contact = batch.data.contact
    active_pairs = []
    reductions = 0
    if all(hasattr(contact, name) for name in ("efc_address", "dim")):
        import warp as wp

        def observe():
            nonlocal reductions
            value = reduce_contacts()
            reductions += 1
            if reductions % SUBSTEPS == 0:
                world = batch._world.long()
                pair = batch._pairs.long()
                address = wp.to_torch(contact.efc_address).reshape(len(world), -1)[:, 0]
                valid = (batch._contact_index < batch._nacon.reshape(-1)[0]) & (world >= 0) & (world < len(lanes))
                valid &= ((pair >= 0) & (pair < batch.model.ngeom)).all(-1) & (address >= 0)
                geom = pair[valid].sort(dim=-1).values
                dimension = wp.to_torch(contact.dim)[valid].long()
                rows = torch.cat((world[valid, None], geom, dimension[:, None]), -1)
                active_pairs.append(torch.unique(rows, dim=0))
            return value

        batch._contacts = observe
    try:
        trace, cost = _solve_branch(engine, probe, actions, lanes, fallback[source_rows])
    finally:
        batch._contacts = reduce_contacts
    if not torch.equal(trace["raw_action"], torch.stack(raw, 1)):
        raise RuntimeError("Executed branch deviated from the registered diagnostic raw action tape")
    trace.pop("reward")
    trace.update(exact_snapshot=matched.exact, exact_snapshot_fields=matched.fields,
                 last_substep_active_geom_pairs=active_pairs if len(active_pairs) == HORIZON else [])
    return trace, cost


def _pair_roles(arm):
    rows = arm["last_substep_active_geom_pairs"]
    if not rows:
        return None
    output = [[set() for _ in range(HORIZON)] for _ in range(len(arm["exact_snapshot"]))]
    for tick, pairs in enumerate(rows):
        for case, first, second, dimension in pairs.tolist():
            output[case][tick].add((first, second, dimension))
    return output


def _compare(engine, baseline, repeat, plus, minus, chosen_direction):
    arms = (baseline, repeat, plus, minus)
    valid = torch.stack([arm["exact_snapshot"] for arm in arms]).all(0)[:, None]
    flags = torch.stack([arm["flags"] for arm in arms])
    valid = _cumulative(valid & (flags[..., 0] & ~flags[..., 1:].any(-1)).all(0))
    controller = baseline["controller_signature"]
    mode = baseline["contact_fraction"] > 0
    same_controller = _cumulative(torch.stack([(arm["controller_signature"] == controller).all(-1)
                                                for arm in arms[1:]]).all(0))
    same_regions = _cumulative(torch.stack([((arm["contact_fraction"] > 0) == mode).flatten(2).all(-1)
                                             for arm in arms[1:]]).all(0))
    pairs = tuple(_pair_roles(arm) for arm in arms)
    sets_measured = all(pair is not None for pair in pairs)
    if sets_measured:
        agree = [[all(pair[case][tick] == pairs[0][case][tick] for pair in pairs[1:])
                  for tick in range(HORIZON)] for case in range(len(valid))]
        same_pairs = _cumulative(torch.as_tensor(agree, device=valid.device))
    else:
        same_pairs = torch.zeros_like(valid)

    task = engine.task
    physical_delta = task.codec.difference(minus["state"], plus["state"])
    repeat_delta = task.codec.difference(baseline["state"], repeat["state"])
    bounded_delta = (plus["bounded_action"] - minus["bounded_action"]) * .5
    command_delta = (plus["normalized_issued_residual"] - minus["normalized_issued_residual"]) * .5
    repeat_command_delta = baseline["normalized_issued_residual"] - repeat["normalized_issued_residual"]
    physical_plus = task.commands.decode(plus["issued_command"])
    physical_minus = task.commands.decode(minus["issued_command"])
    actual = dict(finger_rad=physical_plus.finger_q - physical_minus.finger_q,
                  wrist_translation_m=physical_plus.wrist_pose[..., :3] - physical_minus.wrist_pose[..., :3],
                  wrist_rotation_rad=orientation_error(physical_minus.wrist_pose[..., 3:],
                                                       physical_plus.wrist_pose[..., 3:]))
    magnitude = command_delta.norm(dim=-1)
    excitation = (magnitude >= 1e-6) & (magnitude > 5 * repeat_command_delta.norm(dim=-1))
    excitation = excitation.long().cummax(dim=-1).values.bool()
    finite = torch.isfinite(physical_delta).all(-1) & torch.isfinite(repeat_delta).all(-1)
    strong = {
        name: valid & excitation & finite & _response_significant(
            .5 * physical_delta[..., DELTA_SLICES[name]], repeat_delta[..., DELTA_SLICES[name]], floor,
        )
        for name, floor in OBJECT_RESPONSE_FLOORS.items()
    }
    return dict(valid=valid, same_controller=same_controller, same_contact_regions=same_regions,
                same_active_geom_pairs=same_pairs, active_geom_pairs_measured=sets_measured,
                excited=excitation[:, -1], excited_by_tick=excitation,
                normalized_issued_half_delta=command_delta, bounded_action_half_delta=bounded_delta,
                normalized_issued_projection=(command_delta * chosen_direction[:, None]).sum(-1),
                normalized_issued_repeat_delta=repeat_command_delta, actual_issued_full_delta=actual,
                state_full_delta=physical_delta, repeat_state_delta=repeat_delta, strong=strong)


def _distribution(values):
    values = values.flatten()
    values = values[torch.isfinite(values)]
    if not len(values):
        return dict(count=0, median=None, p95=None)
    return dict(count=len(values), median=float(torch.quantile(values.float(), .5)),
                p95=float(torch.quantile(values.float(), .95)))


def _summary(comparisons):
    anchor = comparisons[_setting_name(*ANCHOR_SETTING)]
    report = {}
    for (epsilon, duration) in SETTINGS:
        name = _setting_name(epsilon, duration)
        probe = comparisons[name]
        valid = probe["valid"][:, -1]
        modes = probe["same_controller"][:, -1] & probe["same_contact_regions"][:, -1]
        active = probe["same_active_geom_pairs"][:, -1]
        row = dict(epsilon=epsilon, pulse_duration_controls=duration, attempted_source_episodes=len(valid),
                   valid_all_four_arms=int(valid.sum()), executed_excitation=int((probe["excited"] & valid).sum()),
                   stable_controller_and_regions=int((valid & modes).sum()),
                   stable_last_substep_geom_pair_sets=int((valid & active).sum()),
                   last_substep_active_sets_measured=bool(probe["active_geom_pairs_measured"].all()),
                   issued_normalized_projection_by_tick=[
                       _distribution(probe["normalized_issued_projection"][valid, tick]) for tick in range(HORIZON)
                   ], response={})
        if duration == ANCHOR_SETTING[1]:
            row["amplitude_ratio_for_a_linear_one_tick_response"] = epsilon / ANCHOR_SETTING[0]
        row["issued_full_difference_l2_by_tick"] = {
            field: [_distribution(command[valid, tick].flatten(1).norm(dim=-1)) for tick in range(HORIZON)]
            for field, command in probe["actual_issued_full_delta"].items()
        }
        for field, component in DELTA_SLICES.items():
            if field not in OBJECT_RESPONSE_FLOORS:
                continue
            scale = 1000. if field == "object_position" else 180. / torch.pi
            delta = .5 * probe["state_full_delta"][..., component]
            repeat = probe["repeat_state_delta"][..., component]
            ref = .5 * anchor["state_full_delta"][:, -1, component]
            strong = probe["strong"][field][:, -1]
            matched = strong & anchor["strong"][field][:, -1]
            matched &= modes & anchor["same_controller"][:, -1] & anchor["same_contact_regions"][:, -1]
            left, right = delta[matched, -1], ref[matched]
            strict = matched & active & anchor["same_active_geom_pairs"][:, -1]
            strict_left, strict_right = delta[strict, -1], ref[strict]
            row["response"][field] = dict(
                unit="mm" if field == "object_position" else "degrees",
                half_delta_by_tick=[_distribution(delta[probe["valid"][:, t], t].norm(dim=-1) * scale)
                                    for t in range(HORIZON)],
                repeat_noise_by_tick=[_distribution(repeat[probe["valid"][:, t], t].norm(dim=-1) * scale)
                                     for t in range(HORIZON)],
                strong_final=int(strong.sum()), strong_final_without_mode_change=int((strong & modes & active).sum()),
                strong_final_matched_to_epsilon_0_05_one_tick=int(matched.sum()),
                paired_amplitude_ratio=_distribution(left.norm(dim=-1) / right.norm(dim=-1).clamp_min(1e-12)),
                paired_response_cosine=_distribution(torch.nn.functional.cosine_similarity(left, right)),
                paired_stable_geom_set_amplitude_ratio=_distribution(
                    strict_left.norm(dim=-1) / strict_right.norm(dim=-1).clamp_min(1e-12),
                ),
                paired_stable_geom_set_response_cosine=_distribution(
                    torch.nn.functional.cosine_similarity(strict_left, strict_right),
                ),
            )
        report[name] = row
    return report


@torch.no_grad()
def audit_contact_pulses(engine, probe_env, development_directory, manifest, *, output, max_sources=MAX_SOURCES,
                         seed=24049, physical_budget=MAX_BUDGET):
    """Replay six fixed diagnostics on each development source, with no Q or training side effects."""
    source = engine.task.physical
    if (probe_env is source or probe_env.model is source.model or probe_env.batch is source.batch
            or probe_env.device.type != "cuda" or probe_env.device != source.device):
        raise ValueError("Use an isolated physical Warp probe on the same device")
    if (probe_env.reference.sha256 != source.reference.sha256
            or not torch.equal(physics_context(probe_env)[:1], engine.task.simulator_context[:1])):
        raise ValueError("Development probe and learner physics differ")
    if not 1 <= max_sources <= MAX_SOURCES or not 0 < physical_budget <= MAX_BUDGET:
        raise ValueError("Use at most 16 sources and at most 8000 attempted physical controls")
    per_cohort = ARM_COUNT * HORIZON * probe_env.num_envs
    if per_cohort > physical_budget:
        raise ValueError("Physical budget cannot fund one complete amplitude/duration cohort")
    _check_manifest(probe_env, manifest)
    started = perf_counter()
    directory, output = Path(development_directory), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    registration_file = output / "contact_pulse_registration.json"
    report_file = output / "contact_pulse_report.json"
    raw_file = output / "contact_pulse_raw.pt"
    if any(path.exists() for path in (registration_file, report_file, raw_file)):
        raise FileExistsError("Use a new output directory for a new development pulse audit")
    cap = min(max_sources, physical_budget // per_cohort * probe_env.num_envs)
    locations, available, seen = _locations(directory, manifest, seed, cap)
    vectors, labels = _directions_for_cases(locations, probe_env.device)
    selected = [{**item, "path": item["path"].name, "direction": label}
                for item, label in zip(locations, labels, strict=True)]
    registration = dict(protocol="development_same_world_local_pulse_v1", split=SPLIT, seed=seed,
                        manifest_sha256=_digest(manifest), development_receipt_sha256=_sha(directory / "collection_report.json"),
                        horizon=HORIZON, settings=SETTINGS, comparison_anchor=ANCHOR_SETTING, selected_cases=selected,
                        snapshot_sha256={path.name: _sha(path) for path in dict.fromkeys(x["path"] for x in locations)},
                        center="frozen deterministic Actor mean projected to the existing interior probe range",
                        pulse="signed fixed direction to each selected raw action for the first d controls",
                        local_development_diagnostic_only=True, gate_credit=False, training_performed=False,
                        active_geom_set=ACTIVE_SET_DESCRIPTION, physical_budget=physical_budget)
    _freeze_json(registration_file, registration)
    probe_env.reset(frames=probe_env.starts[0])
    template, workspace = capture_snapshot(probe_env), _warp_workspace(probe_env.batch)
    cache, raw, score_rows = {}, [], []
    cost = torch.zeros(2, dtype=torch.long, device=probe_env.device)
    n = probe_env.num_envs
    actor = engine.actor
    training = {module: module.training for module in actor.modules()}
    actor.eval()
    try:
        for begin in range(0, len(locations), n):
            stop = min(begin + n, len(locations))
            directions = vectors[begin:stop]
            snapshot = _hydrate(probe_env, locations[begin:stop], cache)
            lanes = torch.arange(n, device=probe_env.device)
            source_rows = lanes % (stop - begin)
            _restore_warp_workspace(probe_env.batch, workspace)
            restore_snapshot(probe_env, template)
            obs = restore_snapshot(probe_env, snapshot, lanes, source_rows=source_rows)[:stop - begin]
            center = _inset(actor(obs))

            def solve(scale, duration):
                trace, spent = _trace_branch(engine, probe_env, snapshot, template, workspace, source_rows,
                                              center, directions, scale, duration)
                cost.add_(spent)
                return trace

            baseline, repeat = solve(0., 0), solve(0., 0)
            settings = {}
            for epsilon, duration in SETTINGS:
                plus, minus = solve(epsilon, duration), solve(-epsilon, duration)
                name = _setting_name(epsilon, duration)
                settings[name] = dict(plus=plus, minus=minus,
                                      metrics=_compare(engine, baseline, repeat, plus, minus, directions))
            raw.append(_cpu(dict(source_begin=begin, source_end=stop, center=baseline, repeat=repeat,
                                 initial_state=snapshot.fields, direction=directions, center_action=center,
                                 settings=settings)))
            score_rows.append({name: dict(row["metrics"]) for name, row in raw[-1]["settings"].items()})
    finally:
        for module, was_training in training.items():
            module.training = was_training
    del cache

    def combine(rows):
        if torch.is_tensor(rows[0]):
            return torch.cat(rows)
        if isinstance(rows[0], dict):
            return {key: combine([row[key] for row in rows]) for key in rows[0]}
        return torch.as_tensor(rows)

    result = combine(score_rows)
    attempted = len(raw) * per_cohort
    completed, substeps = cost.tolist()
    report = dict(protocol=registration["protocol"], split=SPLIT, registration_sha256=_sha(registration_file),
                  distinct_sources_available=available, candidate_snapshot_rows=seen, sources_used=len(selected),
                  control_intervals_attempted=attempted, control_intervals_completed=completed, solver_substeps=substeps,
                  physical_budget_control_intervals=physical_budget, settings=_summary(result),
                  wall_seconds=perf_counter() - started, active_geom_set=ACTIVE_SET_DESCRIPTION,
                  gate_credit=False, q_labels_generated=False, learning_performed=False)
    _store(raw_file, dict(registration=registration, cohorts=raw))
    _freeze_json(report_file, report)
    return report
