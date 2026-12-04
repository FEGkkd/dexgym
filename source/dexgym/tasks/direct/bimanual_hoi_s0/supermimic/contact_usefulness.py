"""Test a frozen four-step reward derivative on isolated physical contact states."""

from dataclasses import asdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
from weakref import ref

import numpy as np
import torch

from ..mdp import ACTION_DIM, orientation_error
from .codec import DELTA_SLICES
from .contact_sampling import _check_manifest, _digest
from .physical_snapshot import (
    PhysicalSnapshot, _restore_warp_workspace, _warp_workspace, capture_snapshot, compare_snapshots, restore_snapshot,
)
from .qualification import _full_interval, _measured_step, _physical_flags, _solved_substeps
from .task_adapter import physics_context, task_memory


HORIZON = 4
ETA = .05
MIN_VALID = 24
WIN_FRACTION = .55
BOOTSTRAP_WEIGHT = .65
SPLIT = "qualification"
ARMS = ("center", "ascent", "descent", "random", "repeat_center")
OUTPUTS = ("contact_usefulness_report.json", "contact_usefulness_raw.pt")
REGISTRATION = "contact_usefulness_registration.json"


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def _physical_config(values):
    return {name: value for name, value in values.items() if name not in ("num_envs", "seed")}


def _candidate_locations(directory, manifest, seed, max_cases, *, horizon=HORIZON, split=SPLIT,
                         current_policy_only=False):
    registration = _read_json(directory / "registration.json")
    receipt = _read_json(directory / "collection_report.json")
    manifest_hash = _digest(manifest)
    if (registration["split"] != split or registration["split_manifest_sha256"] != manifest_hash
            or receipt["split"] != split or receipt["manifest_sha256"] != manifest_hash):
        raise ValueError("The usefulness audit requires the frozen, held-out qualification collection")
    role = manifest["splits"][split]
    begin, end = registration["episode_offset"], receipt["original_episode_end_offset"]
    exclusions = set(manifest.get("anchor_exclusions", {}).get("frames", ()))
    roots = role["episode_start_frames"]
    if not 0 <= begin < end <= len(roots):
        raise ValueError("Invalid qualification episode range")
    locations, seen_rows = {}, 0
    for path in sorted(directory.glob("acquisition-*-snapshot.pt")):
        packet = _load(path)
        candidate, payload = packet["candidate"], packet["snapshot"]
        episode, world, start, cursor, tick = (candidate[key].tolist() for key in
            ("original_episode_id", "source_world", "reset_frame", "reference_cursor", "acquisition_control"))
        contacts = candidate["contact_fraction"]
        if (payload["backend"] != "cuda" or world != payload["world_indices"].tolist()
                or payload["fields"]["progress.cursor"].tolist() != cursor
                or payload["fields"]["progress.steps"].tolist() != tick
                or contacts.shape != (len(episode), 2, 6) or not torch.isfinite(contacts).all()
                or not (contacts > 0).flatten(1).any(-1).all()):
            raise ValueError(f"Config, contact, or state identity mismatch in {path.name}")
        for row, (identity, lane, anchor, frame, age) in enumerate(zip(episode, world, start, cursor, tick, strict=True)):
            offset = identity - role["original_episode_id_start"]
            legal = any(lo <= anchor <= frame and frame + horizon < hi for lo, hi in role["reference_ranges"])
            if (not begin <= offset < end or roots[offset] != anchor or anchor + age != frame
                    or anchor in exclusions or frame in exclusions or not legal
                    or not 0 < age <= manifest["rollout_steps"] or age % manifest["capture_stride"]
                    or (offset - begin) % registration["num_envs"] != lane):
                raise ValueError(f"Snapshot row is outside the frozen qualification split: {path.name}/{row}")
            seen_rows += 1
            if current_policy_only and bool(candidate["behavior"][row]):
                continue
            # Keep the earliest loaded boundary for each independent source episode.
            if identity not in locations:
                locations[identity] = dict(path=path, row=row, original_episode_id=identity, reference_cursor=frame,
                                           reset_frame=anchor, acquisition_control=age, source_world=lane,
                                           loaded_hands=(contacts[row] > 0).any(-1).tolist(),
                                           structured_behavior=bool(candidate["behavior"][row]))
    if seen_rows != receipt["source_candidate_states"] or not locations:
        raise ValueError("Qualification snapshots do not match their acquisition receipt")
    order = sorted(locations, key=lambda identity: sha256(f"{seed}:{identity}".encode()).digest())
    return [locations[identity] for identity in order[:max_cases]], len(locations), seen_rows


def _hydrate(probe, locations, packet_cache):
    """Import the collector's Warp tensors; the contact arena is rebuilt by the next solve."""
    fields = {}
    expected_config = _physical_config(asdict(probe.config))
    for loc in locations:
        path = loc["path"]
        if path not in packet_cache:
            packet_cache[path] = _load(path)["snapshot"]
        payload = packet_cache[path]
        if _physical_config(payload["config"]) != expected_config or payload["backend"] != probe.device.type:
            raise ValueError(f"Physical snapshot and separate probe configurations differ: {path.name}")
        if fields and fields.keys() != payload["fields"].keys():
            raise ValueError("The selected source snapshots use different field contracts")
        for name, value in payload["fields"].items():
            fields.setdefault(name, []).append(value[loc["row"]])
    tensors = {name: torch.stack(rows).to(probe.device) for name, rows in fields.items()}
    worlds = torch.tensor([loc["source_world"] for loc in locations], device=probe.device)
    return PhysicalSnapshot(worlds, tensors, probe.config, probe.device.type, ref(probe))


def _one_imagined(engine, state, memory, context, raw, issued=None):
    task = engine.task
    aux = task.auxiliary(memory)
    if issued is None:
        issued, _ = task.control_target(raw, memory, None)
    successor, contact = engine.wm(state, issued, task.dynamics(state, context, aux))
    torque = task.torque(state, issued, context)
    reward, outcome, _ = task.reward(successor, memory, raw, issued, contact[:, :task.contact_dim].sigmoid(), torque)
    next_memory = task.advance_memory(successor, memory, raw, issued, outcome, None)
    next_state, _ = task.imagine_push(successor, next_memory, aux)
    return next_state, next_memory, reward, task.imagination_done(outcome)


@torch.no_grad()
def _tape(engine, start, memory, context, first, horizon=HORIZON):
    """Generate the nominal future policy tape using only imagined states."""
    task = engine.task
    state, raw = start, first
    actions = []
    for tick in range(horizon):
        actions.append(raw)
        if tick + 1 < horizon:
            state, memory, _, _ = _one_imagined(engine, state, memory, context, raw)
            raw = engine.actor(task.policy_observation(state, memory, task.auxiliary(memory)))
    return torch.stack(actions, dim=1)


def _value(engine, state, memory, context):
    inputs = engine.task.context(state, memory, engine.task.auxiliary(memory), context)
    value = engine.critic(engine.task.critic(inputs))
    return value.reshape(len(state))


def _objective(engine, state, memory, context, tape, gamma, *, first=None, critic_diagnostic=False):
    if first is None:
        first = tape[:, 0]
    issued, _ = engine.task.control_target(first, memory, None)
    alive = state.new_ones(len(state))
    score = torch.zeros_like(alive)
    all_rewards, all_continues = [], []
    horizon = tape.shape[1]
    for tick in range(horizon):
        raw = first if tick == 0 else tape[:, tick]
        state, memory, reward, done = _one_imagined(engine, state, memory, context, raw,
                                                    issued if tick == 0 else None)
        score = score + gamma**tick * alive * reward
        alive = alive * (1 - done)
        all_rewards.append(reward)
        all_continues.append(alive)
    boot = score + BOOTSTRAP_WEIGHT * gamma**horizon * alive * _value(
        engine, state, memory, context) if critic_diagnostic else None
    return score, boot, issued, torch.stack(all_rewards, 1), torch.stack(all_continues, 1)


@torch.no_grad()
def _imagine_arms(engine, start, memory, context, tape, directions, gamma, critic_diagnostic):
    result = {}
    for arm, sign, direction in zip(ARMS, (0., 1., -1., 1., 0.), directions, strict=True):
        first = tape[:, 0] + sign * ETA * direction
        r0, boot, issued, rewards, survives = _objective(
            engine, start, memory, context, tape, gamma, first=first, critic_diagnostic=critic_diagnostic)
        result[arm] = dict(r0_return=r0, r0_plus_critic=boot, first_issued=issued,
                           reward_steps=rewards, complete_prediction=survives.bool().all(-1))
    return result


def _row_parameter_gradients(raw, gradient, parameters):
    """Keep individual Actor VJPs separate so opposing cases cannot cancel."""
    norms, active_parameter_counts = [], []
    for row in range(len(raw)):
        values = torch.autograd.grad(raw[row], parameters, grad_outputs=gradient[row], retain_graph=True,
                                     allow_unused=True)
        live = [value.detach() for value in values if value is not None]
        norms.append(torch.stack([value.square().sum() for value in live]).sum().sqrt())
        active_parameter_counts.append(int(sum((value != 0).sum() for value in live)))
    return torch.stack(norms), torch.tensor(active_parameter_counts, device=raw.device)


@torch.enable_grad()
def _model_direction(engine, start, memory, context, observation, gamma, critic_diagnostic, horizon=HORIZON):
    task = engine.task
    first = engine.actor(observation.detach())
    parameters = tuple(parameter for parameter in engine.actor.parameters() if parameter.requires_grad)
    if not first.requires_grad or not parameters or first.shape != (len(start), ACTION_DIM):
        raise ValueError("Usefulness audit requires a differentiable, frozen deterministic 52D Actor")
    tape = _tape(engine, start, memory, context, first.detach(), horizon)
    score, boot, issued, rewards, survives = _objective(engine, start, memory, context, tape, gamma, first=first,
                                                        critic_diagnostic=critic_diagnostic)
    raw_grad, issued_grad = torch.autograd.grad(score.sum(), (first, issued), retain_graph=True)
    via_issued = torch.autograd.grad(issued, first, grad_outputs=issued_grad, retain_graph=True)[0]
    norms, active_counts = _row_parameter_gradients(first, raw_grad, parameters)
    gradient_norm = raw_grad.norm(dim=-1)
    finite_direction = torch.isfinite(raw_grad).all(-1) & (gradient_norm > 1.e-12)
    valid = finite_direction & torch.isfinite(norms) & torch.isfinite(issued_grad).all(-1)
    valid &= torch.isfinite(tape).flatten(1).all(-1) & torch.isfinite(rewards).all(-1) & survives.bool().all(-1)
    direction = torch.where(finite_direction[:, None], raw_grad / gradient_norm[:, None], 0.).detach()

    def decoder(raw):
        action = task.decode(raw, memory)
        return action.bounded_action, task.commands.encode(action.issued)

    (bounded, _), (bounded_jvp, issued_jvp) = torch.func.jvp(decoder, (first.detach(),), (direction,))
    valid &= torch.isfinite(bounded_jvp).all(-1) & torch.isfinite(issued_jvp).all(-1)
    evidence = dict(raw_gradient=raw_grad.detach(), issued_gradient=issued_grad.detach(),
                    raw_gradient_through_issued=via_issued.detach(),
                    raw_gradient_other_paths=(raw_grad - via_issued).detach(),
                    ascent_direction=direction, actor_parameter_gradient_norm=norms,
                    actor_parameter_nonzero_count=active_counts, raw_at_clamp=first.detach().abs() >= 1.,
                    bounded_at_component_limit=bounded.detach().abs() >= .999,
                    bounded_action_jvp=bounded_jvp.detach(), issued_command_jvp=issued_jvp.detach(),
                    imagined_r0_return=score.detach(), imagined_reward_steps=rewards.detach(),
                    imagined_continues=survives.detach(), finite_valid_direction=valid.detach())
    if boot is not None:
        boot_grad = torch.autograd.grad(boot.sum(), first, retain_graph=True)[0]
        boot_norm, _ = _row_parameter_gradients(first, boot_grad, parameters)
        evidence.update(imagined_r0_plus_critic=boot.detach(), critic_objective_raw_gradient=boot_grad.detach(),
                        critic_objective_actor_parameter_gradient_norm=boot_norm)
    return tape.detach(), evidence


def _repeat_index(n, count, device):
    return torch.arange(n, device=device) % count


@torch.no_grad()
def _actual_branches(engine, probe, snapshot, template, workspace, tape, directions, gamma, critic_diagnostic):
    task = engine.task
    count, horizon = tape.shape[:2]
    all_lanes = torch.arange(probe.num_envs, device=probe.device)
    lanes = all_lanes[:count]
    source_rows = _repeat_index(probe.num_envs, count, probe.device)
    rows = torch.arange(count, device=probe.device)
    scale = tape.new_tensor((0., ETA, -ETA, ETA, 0.))
    branches, cost = {}, torch.zeros(3, dtype=torch.long, device=probe.device)
    for arm_i, arm in enumerate(ARMS):
        _restore_warp_workspace(probe.batch, workspace)
        restore_snapshot(probe, template)
        restore_snapshot(probe, snapshot, all_lanes, source_rows=source_rows)
        comparison = compare_snapshots(snapshot, capture_snapshot(probe, lanes), expected_rows=rows)
        active = comparison.exact.clone()
        action_tape = tape.clone()
        action_tape[:, 0] += scale[arm_i] * directions[arm_i]
        records = []
        for tick in range(horizon):
            # Filler lanes and previously invalid lanes can be handled by the
            # production batch reset; post-terminal samples never enter a return.
            step, elapsed = _measured_step(probe, action_tape[:, tick][source_rows])
            full = _full_interval(elapsed)
            flags = _physical_flags(step, full)
            cost += torch.stack((full.new_tensor(probe.num_envs, dtype=torch.long), full.sum(),
                                 _solved_substeps(probe, elapsed)))
            active &= flags[lanes, 0] & ~flags[lanes, 1:].any(-1)
            active &= torch.isfinite(step.reward.total[lanes])
            records.append(dict(active=active.clone(), flags=flags[lanes], physical_time_s=elapsed[lanes],
                                raw_action=step.action.raw_action[lanes], bounded_action=step.action.bounded_action[lanes],
                                requested=task.commands.encode(step.action.requested)[lanes],
                                issued=task.commands.encode(step.action.issued)[lanes],
                                state=task.codec.encode(step.state)[lanes], reward=step.reward.total[lanes],
                                dropped=step.dropped[lanes], contact_fraction=step.contacts.fraction[lanes],
                                peak_normal_load_n=step.contacts.peak_normal_force[lanes],
                                penetration_m=torch.stack((step.contacts.object_penetration, step.contacts.self_penetration,
                                                           step.contacts.cross_penetration), -1)[lanes]))
        result = {name: torch.stack([step[name] for step in records], 1) for name in records[0]}
        discounts = tape.new_tensor([gamma**tick for tick in range(horizon)])
        result.update(exact_restored=comparison.exact, exact_snapshot_fields=comparison.fields,
                      r0_return=(result["reward"] * discounts).sum(-1), valid=active)
        if critic_diagnostic:
            memory = {key: value[lanes] for key, value in task_memory(probe.progress, probe.history).items()}
            context = task.simulator_context[:1].expand(count, -1)
            value = _value(engine, records[-1]["state"], memory, context)
            result["r0_plus_critic"] = result["r0_return"] + BOOTSTRAP_WEIGHT * gamma**horizon * value
        branches[arm] = result
    return branches, cost


def _metrics(engine, model, branches):
    center, repeat = branches["center"], branches["repeat_center"]
    all_valid = torch.stack([branches[arm]["valid"] for arm in ARMS[:4]]).all(0)
    valid = model["finite_valid_direction"] & all_valid
    restoration = torch.stack([branches[arm]["exact_restored"] for arm in ARMS]).all(0)
    runs = {name: branch["r0_return"] for name, branch in branches.items()}
    valid &= torch.stack([torch.isfinite(runs[arm]) for arm in ARMS[:4]]).all(0)
    movement = {}
    center_cmd = engine.task.commands.decode(center["issued"][:, 0])
    for arm, result in branches.items():
        motion = engine.task.codec.difference(center["state"][:, 0], result["state"][:, 0])
        issued = engine.task.commands.decode(result["issued"][:, 0])
        movement[arm] = dict(command_delta=result["issued"][:, 0] - center["issued"][:, 0],
                             issued_finger_delta_rad=issued.finger_q - center_cmd.finger_q,
                             issued_wrist_position_delta_m=issued.wrist_pose[..., :3] - center_cmd.wrist_pose[..., :3],
                             issued_wrist_rotation_delta_rad=orientation_error(
                                 center_cmd.wrist_pose[..., 3:], issued.wrist_pose[..., 3:]),
                             object_position_delta_m=motion[:, DELTA_SLICES["object_position"]],
                             object_rotation_delta_rad=motion[:, DELTA_SLICES["object_rotation"]],
                             reward_delta=result["reward"][:, 0] - center["reward"][:, 0])
    if "r0_plus_critic" in center:
        diagnostic = {arm: result["r0_plus_critic"] for arm, result in branches.items()}
    else:
        diagnostic = None
    return dict(valid=valid, exact_all_branches=restoration, repeat_valid=repeat["valid"] & center["valid"],
                return_r0=runs, return_r0_plus_critic=diagnostic, first_step=movement,
                ascent_advantage=runs["ascent"] - runs["center"],
                ascent_minus_descent=runs["ascent"] - runs["descent"],
                ascent_minus_random=runs["ascent"] - runs["random"],
                actual_ascent_centered_derivative=(runs["ascent"] - runs["descent"]) / (2 * ETA),
                center_repeat_delta=runs["repeat_center"] - runs["center"],
                exact_cases_per_arm={arm: branches[arm]["exact_restored"] for arm in ARMS},
                valid_cases_per_arm={arm: branches[arm]["valid"] for arm in ARMS})


def _gate(rows, valid, objectives):
    delta = [torch.cat([row["metrics"][key] for row in rows])[valid] for key in objectives]
    repeat_noise = torch.cat([row["metrics"]["center_repeat_delta"].abs() for row in rows])[valid]
    gain = float(torch.quantile(delta[0].double(), .5)) if delta[0].numel() else None
    fractions = [float((values > repeat_noise).double().mean()) if len(values) else None for values in delta]
    passed = bool(len(delta[0]) >= MIN_VALID and gain > 0 and min(fractions) >= WIN_FRACTION)
    return dict(valid_distinct_source_cases=int(valid.sum()), median_ascent_minus_center=gain,
                ascent_greater_than_center_fraction=fractions[0], ascent_greater_than_descent_fraction=fractions[1],
                ascent_greater_than_random_fraction=fractions[2],
                wins_exceed_absolute_same_action_repeat_difference=True,
                ascent_win_counts={key: int((values > repeat_noise).sum()) for key, values in zip(
                    ("center", "descent", "random"), delta, strict=True)},
                passed=passed)


def _summary(values):
    vals = values.double()
    finite = vals[torch.isfinite(vals)]
    return dict(finite_count=len(finite), nonfinite_count=vals.numel() - len(finite),
                p50=float(torch.quantile(finite, .5)) if len(finite) else None,
                p95=float(torch.quantile(finite, .95)) if len(finite) else None)


def _to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    return value


def _json_exclusive(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def audit_contact_usefulness(engine, probe_env, directory, manifest, *, output, max_cases=48, seed=17049,
                             physical_budget=12000, gamma=None, critic_diagnostic=True, horizon=HORIZON,
                             split=SPLIT, current_policy_only=None):
    """Run a new held-out physical comparison without training or modifying the source simulator."""
    source = engine.task.physical
    if horizon not in (1, 2, HORIZON) or split not in ("development", SPLIT):
        raise ValueError("Use a registered held-out split and one, two or four control intervals")
    if current_policy_only is None:
        current_policy_only = horizon in (1, 2)
    protocol = ("matched_open_loop_one_pulse_contact_r0_v1" if horizon == HORIZON and split == SPLIT
                and not current_policy_only else "matched_open_loop_one_pulse_contact_e2")
    if torch.is_inference_mode_enabled():
        raise ValueError("Reward gradient evidence requires autograd and cannot run inside inference_mode")
    if (probe_env is source or probe_env.batch is source.batch or probe_env.model is source.model
            or probe_env.device.type != "cuda" or probe_env.device != source.device):
        raise ValueError("Create a separate Warp probe simulator and model on the same device")
    if not MIN_VALID <= max_cases <= 128 or seed < 0 or not 0 < physical_budget <= 20000:
        raise ValueError("Use 24–128 candidate episodes and an explicit bounded physical budget")
    _check_manifest(probe_env, manifest)
    model_fields = ("qpos0", "body_mass", "body_inertia", "geom_friction", "geom_size", "geom_pos", "geom_quat",
                    "geom_contype", "geom_conaffinity", "jnt_axis", "jnt_range", "actuator_ctrlrange",
                    "actuator_forcerange", "actuator_gainprm", "actuator_biasprm")
    if (source.reference.sha256 != probe_env.reference.sha256
            or _physical_config(asdict(source.config)) != _physical_config(asdict(probe_env.config))
            or any(not np.array_equal(getattr(source.model, key), getattr(probe_env.model, key)) for key in model_fields)
            or source.model.opt.timestep != probe_env.model.opt.timestep
            or source.model.opt.solver != probe_env.model.opt.solver
            or not torch.equal(physics_context(probe_env)[:1], engine.task.simulator_context[:1])):
        raise ValueError("Model and separate physical probe do not share the reference, R0 and dynamics configuration")
    gamma = float(engine.cfg.gamma if gamma is None else gamma)
    if not 0. < gamma <= 1.:
        raise ValueError("Discount must be in (0, 1]")
    directory, output = Path(directory), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in (*OUTPUTS, REGISTRATION)):
        raise FileExistsError("Use a new output directory for held-out reward testing")
    locations, available, candidate_rows = _candidate_locations(
        directory, manifest, seed, max_cases, horizon=horizon, split=split, current_policy_only=current_policy_only)
    batch_cost = len(ARMS) * horizon * probe_env.num_envs
    maximum_batches = physical_budget // batch_cost
    if not maximum_batches:
        raise ValueError("Physical budget cannot solve one complete candidate batch")
    locations = locations[:maximum_batches * probe_env.num_envs]

    snapshots = {path.name: _sha(path) for path in dict.fromkeys(item["path"] for item in locations)}
    thresholds = dict(min_distinct_source_cases=MIN_VALID, median_ascent_minus_center_strictly_positive=True,
                      min_win_fraction_for_each_comparison=WIN_FRACTION,
                      comparison_margin="measured absolute same-action return replicate difference",
                      minimum_issued_gradient_cases_per_hand_channel=4)
    registration = dict(protocol=protocol, split=split,
                        split_manifest_sha256=_digest(manifest), collection_receipt_sha256=_sha(
                            directory / "collection_report.json"), reference_sha256=manifest["reference_sha256"],
                        gamma=gamma, horizon_control_intervals=horizon, raw_action_pulse_l2=ETA, seed=seed,
                        thresholds=thresholds, selected=[{**loc, "path": loc["path"].name} for loc in locations],
                        snapshot_sha256=snapshots, physical_budget_control_intervals=physical_budget,
                        bootstrap_diagnostic=critic_diagnostic)
    if protocol.endswith("e2"):
        from .train import module_hash

        campaign_path = directory / "campaign_manifest.json"
        campaign = _read_json(campaign_path)
        registration["current_policy_source_only"] = bool(current_policy_only)
        registration["evaluated_actor_sha256"] = module_hash(engine.actor)
        registration["evaluated_wm_sha256"] = module_hash(engine.wm)
        registration["source_actor_sha256"] = campaign.get("source_actor_sha256")
        registration["source_campaign_sha256"] = _sha(campaign_path)
        if current_policy_only and (campaign.get("diagnostic_only") is not False
                                    or registration["source_actor_sha256"] != registration["evaluated_actor_sha256"]):
            raise ValueError("Current-policy physical source has a different Actor or is only a diagnostic collection")
    _json_exclusive(output / REGISTRATION, registration)

    rows, costs = [], []
    packet_cache = {}
    generator = torch.Generator(device=probe_env.device).manual_seed(seed)
    modules = {module: module.training for root in (engine.actor, engine.wm, engine.critic) for module in root.modules()}
    for module in modules:
        module.training = False
    try:
        with torch.no_grad():
            probe_env.reset(frames=probe_env.starts[0])
            template = capture_snapshot(probe_env)
            workspace = _warp_workspace(probe_env.batch)
        for begin in range(0, len(locations), probe_env.num_envs):
            selected = locations[begin:begin + probe_env.num_envs]
            snapshot = _hydrate(probe_env, selected, packet_cache)
            lanes = torch.arange(len(selected), device=probe_env.device)
            with torch.no_grad():
                _restore_warp_workspace(probe_env.batch, workspace)
                restore_snapshot(probe_env, template)
                observation = restore_snapshot(probe_env, snapshot, lanes, source_rows=lanes)[lanes]
                memory = {name: value[lanes] for name, value in task_memory(probe_env.progress, probe_env.history).items()}
                start = engine.task.codec.encode(probe_env._state)[lanes]
                context = engine.task.simulator_context[:1].expand(len(lanes), -1)
            tape, model = _model_direction(engine, start, memory, context, observation, gamma, critic_diagnostic, horizon)
            random = torch.randn(tape[:, 0].shape, device=probe_env.device, generator=generator)
            random = random / random.norm(dim=-1, keepdim=True)
            ascent = model["ascent_direction"]
            directions = (ascent, ascent, ascent, random, ascent)
            imagined_arms = _imagine_arms(engine, start, memory, context, tape, directions, gamma, critic_diagnostic)
            branches, cost = _actual_branches(engine, probe_env, snapshot, template, workspace, tape, directions,
                                              gamma, critic_diagnostic)
            for arm, direction, sign in zip(ARMS, directions, (0., 1., -1., 1., 0.), strict=True):
                issued_raw = branches[arm]["raw_action"]
                pulse = issued_raw[:, 0] - tape[:, 0]
                if (not torch.equal(issued_raw[:, 1:], tape[:, 1:])
                        or not torch.allclose(pulse, ETA * sign * direction, rtol=0, atol=2e-6)):
                    raise ValueError("Physical branch deviates from its registered one-pulse raw action tape")
            metrics = _metrics(engine, model, branches)
            metadata = [{**item, "path": item["path"].name} for item in selected]
            rows.append(_to_cpu(dict(cases=metadata, model=model, imagined_arms=imagined_arms, raw_center_tape=tape,
                                     random_direction=random, raw_branches=branches, metrics=metrics)))
            costs.append(cost.cpu())
    finally:
        for module, previous_training in modules.items():
            module.training = previous_training

    repeat = torch.cat([row["metrics"]["repeat_valid"] for row in rows])
    valid = torch.cat([row["metrics"]["valid"] for row in rows]) & repeat
    gate = _gate(rows, valid, ("ascent_advantage", "ascent_minus_descent", "ascent_minus_random"))
    attempted, completed, substeps = torch.stack(costs).sum(0).tolist()
    report = dict(protocol=protocol, status="PASS" if gate["passed"] else "FAIL",
                  split=split, split_manifest_sha256=_digest(manifest), reference_sha256=manifest["reference_sha256"],
                  gamma=gamma, horizon_control_intervals=horizon, raw_action_pulse_l2=ETA, seed=seed,
                  tail_action_source="Nominal imagined Actor actions, fixed across physical and imagined arms",
                  thresholds=thresholds, usefulness_registration_sha256=_sha(output / REGISTRATION),
                  candidate_rows=candidate_rows, available_distinct_source_episodes=available,
                  attempted_distinct_source_episodes=len(locations),
                  exact_restores_by_arm={arm: sum(int(row["metrics"]["exact_cases_per_arm"][arm].sum()) for row in rows)
                                         for arm in ARMS},
                  valid_branches_by_arm={arm: sum(int(row["metrics"]["valid_cases_per_arm"][arm].sum()) for row in rows)
                                         for arm in ARMS},
                  physical_cost=dict(attempted_control_intervals=attempted, completed_control_intervals=completed,
                                     solver_substeps=substeps, budget_control_intervals=physical_budget),
                  snapshots=snapshots,
                  bootstrap_diagnostic=None, learning_performed=False)
    if protocol.endswith("e2"):
        report.update(r0_gate=gate, evaluated_actor_sha256=registration["evaluated_actor_sha256"],
                      evaluated_wm_sha256=registration["evaluated_wm_sha256"],
                      source_actor_sha256=registration["source_actor_sha256"],
                      source_campaign_sha256=registration["source_campaign_sha256"],
                      current_policy_source_only=bool(current_policy_only))
    if horizon == HORIZON:
        report["r0_four_step_gate"] = gate

    def model_cat(name):
        return torch.cat([row["model"][name] for row in rows])

    report["gradient_path"] = dict(
        channel_denominator=len(locations) * ACTION_DIM,
        raw_clamp_channels=int(model_cat("raw_at_clamp").sum()),
        bounded_component_saturated_channels=int(model_cat("bounded_at_component_limit").sum()),
        raw_gradient_l2=_summary(model_cat("raw_gradient").norm(dim=-1)),
        raw_gradient_through_issued_l2=_summary(model_cat("raw_gradient_through_issued").norm(dim=-1)),
        raw_gradient_other_paths_l2=_summary(model_cat("raw_gradient_other_paths").norm(dim=-1)),
        bounded_jacobian_ascent_jvp_l2=_summary(model_cat("bounded_action_jvp").norm(dim=-1)),
        issued_jacobian_ascent_jvp_l2=_summary(model_cat("issued_command_jvp").norm(dim=-1)),
        actor_parameter_gradient_l2=_summary(model_cat("actor_parameter_gradient_norm")),
        actor_parameter_nonzero_count=_summary(model_cat("actor_parameter_nonzero_count")))
    command = model_cat("issued_command_jvp")
    raw = model_cat("raw_gradient_through_issued")
    actor_live = model_cat("actor_parameter_gradient_norm") > 1.e-10
    viable = valid & actor_live & torch.isfinite(command).all(-1) & torch.isfinite(raw).all(-1)
    clamp = model_cat("raw_at_clamp")
    nonzero = raw.abs() > 1.e-10
    issued_groups = {
        "left_fingers": (slice(0, 20), slice(0, 20)),
        "right_fingers": (slice(20, 40), slice(20, 40)),
        "left_wrist": ((40, 41, 42, *range(46, 55)), (40, 41, 42, 46, 47, 48)),
        "right_wrist": ((43, 44, 45, *range(55, 64)), (43, 44, 45, 49, 50, 51)),
    }
    groups = {}
    for name, (command_channels, raw_channels) in issued_groups.items():
        magnitude = command[:, command_channels].norm(dim=-1)
        relevant = raw[:, raw_channels].norm(dim=-1) > 1.e-10
        groups[name] = {
            "nonzero_issued_jvp_and_raw_gradient_cases": int((viable & (magnitude > 1.e-8) & relevant).sum()),
            "issued_jvp": _summary(magnitude[viable]), "raw_vjp": _summary(raw[:, raw_channels].norm(dim=-1)[viable]),
        }
    report["gradient_path"]["groups"] = groups
    report["gradient_path"]["raw_zero_gradient_channels"] = int((~nonzero).sum())
    report["gradient_path"]["raw_clamp_nonzero_gradient_channels"] = int((clamp & nonzero).sum())
    report["gradient_path"]["viable_actor_cases"] = int(viable.sum())
    report["reward_usefulness_pass"] = bool(gate["passed"])
    report["actor_command_gradient_pass"] = bool(
        viable.sum() >= MIN_VALID
        and all(value["nonzero_issued_jvp_and_raw_gradient_cases"] >= 4 for value in groups.values()))
    movement_names = ("issued_finger_delta_rad", "issued_wrist_position_delta_m", "issued_wrist_rotation_delta_rad",
                      "object_position_delta_m", "object_rotation_delta_rad")
    report["first_step"] = {}
    for arm in ARMS[1:]:
        differences = {key: torch.cat([row["metrics"]["first_step"][arm][key] for row in rows])[valid]
                       for key in (*movement_names, "reward_delta")}
        report["first_step"][arm] = {name: _summary(differences[name].norm(dim=-1)) for name in movement_names}
        report["first_step"][arm]["real_r0_reward_delta"] = _summary(differences["reward_delta"])
    report["actual_r0_returns"] = {arm: _summary(torch.cat([row["metrics"]["return_r0"][arm] for row in rows])[valid])
                                    for arm in ARMS}
    if protocol.endswith("e2"):
        report["measured_physical_contact"] = {
            arm: dict(maximum_control_peak_normal_load_n=_summary(
                torch.cat([row["raw_branches"][arm]["peak_normal_load_n"] for row in rows])[valid].amax((1, 2, 3))),
                      hand_object_maximum_penetration_mm=_summary(
                torch.cat([row["raw_branches"][arm]["penetration_m"] for row in rows])[valid, :, 0].amax(1) * 1000))
            for arm in ARMS}
    report["imagined_r0_returns"] = {arm: _summary(
        torch.cat([row["imagined_arms"][arm]["r0_return"] for row in rows])[valid]) for arm in ARMS}
    repeat_delta = torch.cat([row["metrics"]["center_repeat_delta"] for row in rows])
    report["center_repeat_absolute_r0_return_difference"] = _summary(repeat_delta[repeat].abs())
    derivative = torch.cat([row["metrics"]["actual_ascent_centered_derivative"] for row in rows])
    report["actual_r0_centered_ascent_derivative"] = _summary(derivative[valid])
    hands = torch.as_tensor([item["loaded_hands"] for item in locations], dtype=torch.bool)
    report["initial_loaded_hands"] = {
        name: dict(attempted=int(mask.sum()), jointly_valid=int((mask & valid).sum()))
        for name, mask in (
            ("left_only", hands[:, 0] & ~hands[:, 1]), ("right_only", ~hands[:, 0] & hands[:, 1]),
            ("both", hands.all(-1)))}
    if critic_diagnostic:
        composed = {arm: torch.cat([row["metrics"]["return_r0_plus_critic"][arm] for row in rows]) for arm in ARMS}
        report["bootstrap_diagnostic"] = dict(
            coefficient=BOOTSTRAP_WEIGHT * gamma**horizon, critic_status="UNQUALIFIED", gate_credit=False,
            same_r0_ascent_direction=True, imagined_return=_summary(model_cat("imagined_r0_plus_critic")),
            imagined_actor_parameter_gradient_l2=_summary(model_cat("critic_objective_actor_parameter_gradient_norm")),
            actual_returns={arm: _summary(value[valid]) for arm, value in composed.items()},
            actual_ascent_minus_center=_summary((composed["ascent"] - composed["center"])[valid]))
    with (output / OUTPUTS[1]).open("xb") as stream:
        torch.save(dict(rows=rows, report=report), stream)
    _json_exclusive(output / OUTPUTS[0], report)
    return report
