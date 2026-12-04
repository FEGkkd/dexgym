"""Staged Cube1 policy updates authorized by a frozen V1-E.1 qualification receipt."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from .config import R0_GRAVITY, R0_REWARD, V1E_ENV_HORIZON, make_physical_env
from .diagnostics import compare_imagined_return, watchdog_allows
from .evaluate import write_json
from .qualification import _clock, _full_interval, _solved_substeps, prediction_report
from .replay import CubeReplay
from .train import (
    BASELINE, advance_policy, bind_outputs, collect, evaluate, file_hash, log_event, module_hash, train_world_model,
)


HORIZON = 4
WORLDS = 512
PHYSICAL_STEPS = 2
WM_BATCHES = 3
CRITIC_WINDOW = 16
CRITIC_BATCH = 96
GATES = ("prediction_pass", "action_gradient_pass", "reward_usefulness_pass", "actor_command_gradient_pass",
         "arm_qualification", "formal_actor_training_authorized")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _require_authorized(args, engine, scene, gate):
    path = Path(getattr(args, "gate", None) or getattr(args, "qualification_gate", None) or "")
    if not path.is_file() or _read(path) != gate:
        raise ValueError("Supply the archived independent qualification gate receipt")
    checkpoint = Path(args.checkpoint)
    digest = file_hash(checkpoint)
    campaign_path = path.parent / "campaign_manifest.json"
    campaign = _read(campaign_path)
    contact_manifest_sha = file_hash(args.contact_manifest)
    if (gate["checkpoint_sha256"] != digest or gate["primary_horizon"] != HORIZON
            or any(gate.get(name) is not True for name in GATES)
            or gate.get("formal_actor_training") is not False
            or campaign.get("source_wm_sha256") != digest
            or campaign.get("contact_manifest_sha256") != contact_manifest_sha
            or campaign.get("scene_identity") != scene or campaign.get("diagnostic_only") is True):
        raise ValueError("Independent four-step receipt does not authorize this model and physical experiment")
    meta = _read(checkpoint.with_suffix(".json"))
    if (meta["checkpoint_sha256"] != digest or meta["identity"] != scene or meta["reward"] != asdict(R0_REWARD)
            or not meta.get("actor_sha256") or not meta.get("wm_sha256")
            or module_hash(engine.actor) != meta["actor_sha256"] or module_hash(engine.wm) != meta["wm_sha256"]
            or engine.task.reward_config != R0_REWARD or engine.task.physical.config.reward != R0_REWARD):
        raise ValueError("Loaded Actor, world model or R0 differs from the authorized checkpoint")
    physical = engine.task.physical
    if (physical.num_envs != WORLDS or engine.env.num_envs != WORLDS or not isinstance(engine.buffer, CubeReplay)
            or not engine.buffer.size or engine.buffer.physics is not engine.env
            or physical.config.horizon != V1E_ENV_HORIZON or physical.config.gravity != R0_GRAVITY
            or engine.cfg.horizon != HORIZON or engine.cfg.utd != .5 or engine.cfg.actor_bootstrap_weight != .65
            or not engine.cfg.profile_training):
        raise ValueError("Policy stage requires the loaded 512-world R0 Engine and qualified four-step learner")
    return dict(gate_sha256=file_hash(path), qualification_campaign_sha256=file_hash(campaign_path),
                contact_manifest_sha256=contact_manifest_sha, qualified_checkpoint_sha256=digest)


def _merged_ranges(ranges):
    merged = []
    for start, end in sorted(ranges):
        if not 0 <= start < end or (merged and start < merged[-1][1]):
            raise ValueError("Expected ordered, nonoverlapping half-open reference ranges")
        if merged and merged[-1][1] == start:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged


def _overlap(left, right):
    return any(max(a, c) < min(b, d) for a, b in left for c, d in right)


def _start_pool(starts, ranges, steps, excluded):
    starts = np.asarray(starts, dtype=np.int64)
    inside = np.zeros(len(starts), dtype=bool)
    for begin, end in ranges:
        inside |= (starts >= begin) & (starts + steps < end)
    return np.sort(starts[inside & ~np.isin(starts, excluded)])


def _online_rows(buffer, steps):
    return buffer.chronological()[-steps:]


class _ReplayJournal:
    """Preserve only preexisting ring rows which the current stage may overwrite."""

    def __init__(self, buffer):
        self.buffer = buffer
        self.live_rows = set(buffer.chronological().cpu().tolist())
        self.fields = {}
        names = ("size", "ptr", "wrapped", "steps_added", "generation")
        self.header = {name: getattr(buffer, name) for name in names if hasattr(buffer, name)}

    def before_collection(self, steps):
        buffer = self.buffer
        slot = buffer.ptr
        for _ in range(steps):
            if slot in self.live_rows and slot not in self.fields:
                self.fields[slot] = (
                    buffer.ticks[slot].cpu().clone(),
                    {name: values[slot].to("cpu", copy=True) for name, values in buffer.data.items()},
                )
            slot += 1
            if slot == buffer.capacity:
                slot = buffer.reserve_steps

    def restore(self):
        buffer = self.buffer
        for row, (tick, fields) in self.fields.items():
            buffer.ticks[row].copy_(tick)
            for name, previous in fields.items():
                buffer.data[name][row].copy_(previous)
        for name, value in self.header.items():
            setattr(buffer, name, value)
        buffer.pools.clear()
        if hasattr(buffer, "_failure_pools"):
            buffer._failure_pools.clear()


def _td_lambda(reward, done, valid, next_value, gamma, lam):
    """Use only measured successor observations; terminal and masked tails have no value."""
    carry = torch.where(valid[:, -1], next_value[:, -1], 0.)
    targets = torch.zeros_like(reward)
    for index in reversed(range(reward.shape[1])):
        live = valid[:, index] & ~done[:, index]
        resume = (1 - lam) * next_value[:, index] + lam * carry
        carry = torch.where(valid[:, index], reward[:, index] + gamma * torch.where(live, resume, 0.), 0.)
        targets[:, index] = carry
    return targets


@torch.no_grad()
def _critic_batch(engine, generator):
    batch = engine.buffer.sample(CRITIC_BATCH, CRITIC_WINDOW + 1, split="train", generator=generator)
    phase = batch["mask"].bool() & batch["valid"] & batch["full_step"]
    phase &= ~batch["command_infeasible"] & ~batch["numerical_failure"] & ~batch["solver_overflow"]
    valid = phase.long().cumprod(1).bool()
    same_episode = batch["episode_id"][:, 1:] == batch["episode_id"][:, :-1]
    same_generation = batch["generation_id"][:, 1:] == batch["generation_id"][:, :-1]
    next_cursor = batch["reference_cursor"][:, 1:] == batch["next_reference_cursor"][:, :-1]
    next_valid = valid[:, 1:] & (same_episode & same_generation & next_cursor).long().cumprod(1).bool()
    valid = torch.cat((valid[:, :1], next_valid), 1)
    task = engine.task
    batch_size, length = valid.shape
    state, aux = batch["x"].flatten(0, 1), batch["aux"].flatten(0, 1)
    memory = task.decode_memory(batch["m"].flatten(0, 1))
    sim = task.simulator_context[batch["env"]][:, None].expand(-1, length, -1).flatten(0, 1)
    features = task.critic(task.context(state, memory, aux, sim)).reshape(batch_size, length, -1)
    valid &= torch.isfinite(features).all(-1)
    valid = valid.long().cumprod(1).bool()
    current = valid[:, :-1]
    if not current.any():
        raise RuntimeError("Critic warm-up has no valid measured training transitions")
    if bool((batch["env"] >= engine.buffer.train_end).any()):
        raise RuntimeError("Critic warm-up received a held-out replay lane")
    reward = batch["reward"][:, :-1]
    r0 = (R0_REWARD.object_weight * batch["object_tracking_reward"][:, :-1]
          + R0_REWARD.hand_weight * batch["hand_tracking_reward"][:, :-1] - batch["action_regularization"][:, :-1])
    if not torch.allclose(reward[current], r0[current], rtol=1.e-5, atol=2.e-6):
        raise RuntimeError("Historical replay rewards do not match measured R0 terms")
    done = batch["done"][:, :-1] | ~valid[:, 1:]
    return features, reward, done, current, valid[:, 1:]


def _warm_critic(engine, output, accounting, seed, batches):
    if not 32 <= batches <= 512:
        raise ValueError("Use 32–512 measured Critic warm-up minibatches")
    generator = torch.Generator(device=engine.device).manual_seed(seed)
    witness_rng = torch.Generator(device=engine.device).manual_seed(seed + 1)
    witness_x, witness_reward, witness_done, witness_mask, _ = _critic_batch(engine, witness_rng)
    witness_features = witness_x[:, :-1][witness_mask]
    witness_targets = _td_lambda(witness_reward, witness_done, witness_mask, torch.zeros_like(witness_reward),
                                 engine.cfg.gamma, 1.)[witness_mask]

    @torch.no_grad()
    def witness_mse():
        return float((engine.critic(witness_features) - witness_targets).square().mean())

    actor, wm = module_hash(engine.actor), module_hash(engine.wm)
    before = module_hash(engine.critic)
    initial_witness = witness_mse()
    initial_batches = batches // 4
    losses, target_means = [], []
    sampled = 0
    for index in range(batches):
        features, reward, done, valid, next_valid = _critic_batch(engine, generator)
        with torch.no_grad():
            x = features[:, :-1][valid]
            if index < initial_batches:
                successor_value = torch.zeros_like(reward)
                lam = 1.
            else:
                flat = engine.critic(features[:, 1:].flatten(0, 1)).reshape_as(reward)
                successor_value = torch.where(next_valid, engine.limit_value(flat), 0.)
                lam = engine.cfg.lam
            target = _td_lambda(reward, done, valid, successor_value, engine.cfg.gamma, lam)[valid]
            engine.critic.norm.update(x)
        loss = (engine.critic(x) - target).square().mean()
        engine.optimize("critic", loss)
        accounting["critic_warmup_batches"] += 1
        sampled += len(target)
        losses.append(float(loss.detach()))
        target_means.append(float(target.mean()))
    if (module_hash(engine.actor) != actor or module_hash(engine.wm) != wm
            or module_hash(engine.critic) == before):
        raise RuntimeError("Measured Critic warm-up must change only the Critic")
    accounting["critic_warmup_measured_reward_samples"] += sampled
    final_witness = witness_mse()
    if not np.isfinite([initial_witness, final_witness]).all():
        raise FloatingPointError("Nonfinite Critic warm-up witness")
    report = dict(measured_history_window=CRITIC_WINDOW, window_batch_size=CRITIC_BATCH,
                  fitted_zero_tail_batches=initial_batches, td_lambda_batches=batches - initial_batches,
                  gamma=engine.cfg.gamma, lambda_=engine.cfg.lam, TD_target_source=(
                      "R0 measured rewards, pre-update trained Critic on recorded same-episode successors"),
                  actor_updates=0, wm_updates=0, optimizer_steps=batches, sampled_transitions=sampled,
                  diagnostic_train_only_measured_zero_tail_count=len(witness_targets),
                  diagnostic_zero_tail_mse_initial=initial_witness, diagnostic_zero_tail_mse_final=final_witness,
                  loss=losses, target_mean=target_means, critic_sha256=module_hash(engine.critic))
    write_json(output / "critic_warmup.json", report)
    return report


def _native_accepts(report, reference):
    full, baseline = report["full"], reference["full"]
    pose = (full.get("observed_time_metrics") or {}).get("object", {})
    old_pose = (baseline.get("observed_time_metrics") or {}).get("object", {})
    checks = dict(native_1g=report["backend"] == "Native MuJoCo" and report["gravity_g"] == 1.,
                  completed=full["qualified_full_motion"] and full["observed_control_intervals"] == 640,
                  no_solver_or_drop=not full["numerical_failure"] and not full["unexpected_drops"],
                  all_fixed_windows_completed=all(window["complete"] == window["count"] == 6
                                                  for window in report["windows"].values()))
    tolerances = {"rms": 1., "p95": 2.}
    for channel in ("position_mm", "rotation_deg"):
        for name, tolerance in tolerances.items():
            actual = pose.get(channel, {}).get(name)
            original = old_pose.get(channel, {}).get(name)
            checks[f"{channel}_{name}"] = actual is not None and original is not None and actual <= original + tolerance
    checks["no_fixed_window_precision_regression"] = all(
        report["windows"][length]["precision_pass"] >= reference["windows"][length]["precision_pass"]
        for length in ("50", "150"))
    baseline_perturb = reference["perturbations"]["cases"]
    candidate_perturb = report["perturbations"]["cases"]
    checks["matched_perturbations"] = candidate_perturb.keys() == baseline_perturb.keys()
    checks["no_lost_previously_complete_perturbation"] = checks["matched_perturbations"] and all(
        not baseline_perturb[name]["complete"] or candidate_perturb[name]["complete"] for name in baseline_perturb)
    checks["perturbations_finite"] = all(not case["numerical_failure"] for case in candidate_perturb.values())
    depth = (full.get("observed_time_metrics") or {}).get("max_penetration_mm", {})
    old_depth = (baseline.get("observed_time_metrics") or {}).get("max_penetration_mm", {})
    checks["depth_within_baseline_plus_2mm"] = bool(old_depth) and all(
        depth.get(key) is not None and depth[key] <= value + 2. for key, value in old_depth.items())
    return dict(pass_=all(checks.values()), checks=checks, pose_tolerance_mm_or_deg=tolerances,
                depth_regression_tolerance_mm=2.)


def _evaluate_native(engine, asset, reference, starts, path, accounting, baseline_dir):
    report = evaluate(engine, asset, reference, starts, path, accounting, diagnostics=True, baseline_dir=baseline_dir)
    cases = [report["full"], *(case for window in report["windows"].values() for case in window["cases"]),
             *report["perturbations"]["cases"].values(), *report["dependency"].values()]
    counts = [case["physics_steps_from_clock"] for case in cases]
    accounting["native_evaluation_solver_substeps"] += sum(count for count in counts if count is not None)
    accounting["native_evaluation_clock_missing_cases"] += sum(count is None for count in counts)
    return report


def _watchdog(engine, probe, accounting, seed, baseline=None):
    began = engine.profile_time()
    primary_solve = probe.batch.step
    counts = torch.zeros(3, dtype=torch.long, device=probe.device)

    def measured_solve(issued):
        start = _clock(probe)
        contacts = primary_solve(issued)
        elapsed = _clock(probe) - start
        counts.add_(torch.stack(((elapsed > 0.).sum(), _full_interval(elapsed).sum(),
                                 _solved_substeps(probe, elapsed))))
        return contacts

    probe.batch.step = measured_solve
    try:
        actual = compare_imagined_return(engine, probe, horizon=HORIZON)
    finally:
        probe.batch.step = primary_solve
    executed, completed, substeps = counts.tolist()
    actual["actual_controls"] = dict(attempted=actual["independent_physical_transitions"], executed=executed,
                                     completed=completed, solver_substeps=substeps)
    accounting["watchdog_seconds"] += engine.profile_time() - began
    accounting["watchdog_physical_transitions"] += executed
    accounting["watchdog_physical_solver_substeps"] += substeps
    ordinary = prediction_report(engine, split="development", batch=256, seed=seed)
    allow_actual = watchdog_allows(actual, actual if baseline is None else baseline["physical"])
    return dict(physical=actual, prediction=ordinary, passed=bool(
        allow_actual and completed == actual["independent_physical_transitions"]
        and ordinary["horizons"][str(HORIZON)]["pass"]))


def _contact_development(engine, args, manifest):
    # Import only after the mandatory qualification receipt has matched.
    from .contact_repair import contact_data, development_evaluation

    data = contact_data([Path(args.development_data)], manifest, engine.device, "development")
    result = development_evaluation(engine, data, ordinary=False)
    passed = (result["prediction"]["horizons"][str(HORIZON)]["pass"]
              and result["gradient"]["horizons"][str(HORIZON)]["pass"])
    return data, dict(passed=bool(passed), **result)


def _restore_trusted(engine, path, journal):
    if journal is not None:
        journal.restore()
    meta = _read(path.with_suffix(".json"))
    sampling = path.parent / meta["sampling_file"]
    if file_hash(path) != meta["checkpoint_sha256"] or file_hash(sampling) != meta["sampling_sha256"]:
        raise ValueError("Rollback checkpoint or sampling state failed its recorded hash")
    engine.load(path)
    state = torch.load(sampling, weights_only=True, map_location="cpu")
    engine.task.physical.rng.set_state(state["reset_rng"])
    engine.task.explorer.load_state_dict(state["exploration"])
    engine.task.explorer.episode.fill_(-1)
    engine.obs = engine.env.reset()[0]["policy"]
    if (module_hash(engine.actor) != meta["actor_sha256"] or module_hash(engine.wm) != meta["wm_sha256"]):
        raise RuntimeError("Rollback did not restore the last trusted Actor and world model")


def _accounting():
    names = ("actor_updates", "imagined_transitions", "actor_seconds", "critic_seconds", "wm_seconds",
             "wm_batches", "wm_training_samples", "online_physical_transitions", "physical_solver_substeps",
             "collection_seconds", "watchdog_seconds", "watchdog_physical_transitions",
             "watchdog_physical_solver_substeps", "native_evaluation_seconds", "native_evaluation_control_intervals",
             "native_evaluation_solver_substeps", "native_evaluation_clock_missing_cases", "critic_warmup_batches",
             "critic_warmup_measured_reward_samples", "online_attempted_controls")
    return dict.fromkeys(names, 0)


def run_qualified_policy(args, engine, asset, reference, starts, scene, gate):
    """Advance P0, P1, and P2 only through their precommitted policy milestones."""
    gate_identity = _require_authorized(args, engine, scene, gate)
    manifest = _read(args.contact_manifest)
    if manifest["reference_sha256"] != reference.sha256 or manifest["physical_horizon"] != V1E_ENV_HORIZON:
        raise ValueError("Frozen contact manifest does not describe the qualified physical rollout")
    ranges = {name: _merged_ranges(manifest["splits"][name]["reference_ranges"])
              for name in ("train", "development", "qualification")}
    if any(_overlap(ranges[left], ranges[right]) for left, right in (
            ("train", "development"), ("train", "qualification"), ("development", "qualification"))):
        raise ValueError("Online training and both holdouts must have disjoint reference ranges")
    excluded = manifest.get("anchor_exclusions", {}).get("frames", ())
    training_starts = _start_pool(starts, ranges["train"], V1E_ENV_HORIZON, excluded)
    development_starts = _start_pool(starts, ranges["development"], HORIZON + 1, excluded)
    if not len(training_starts) or not len(development_starts):
        raise ValueError("The frozen split has no fully-contained legal training rollout or development watchdog start")
    stage = getattr(args, "policy_stage", "P0")
    p0 = int(getattr(args, "p0_updates", 16))
    interval = int(getattr(args, "policy_watchdog_interval", 10))
    worlds = int(getattr(args, "policy_watchdog_worlds", 32))
    critic_batches = int(getattr(args, "critic_warmup_batches", 128))
    if stage not in ("P0", "P1", "P2") or not 10 <= p0 <= 20 or not 1 <= interval <= 20 or not 4 <= worlds <= 64:
        raise ValueError("Use the registered P0/P1/P2 policy budgets and bounded development watchdog")
    if not 32 <= critic_batches <= 512:
        raise ValueError("Critic warm-up must use 32–512 minibatches")
    plan = list(zip(("P0", "P1", "P2"), (p0, 100, 500), strict=True))
    plan = plan[:("P0", "P1", "P2").index(stage) + 1]

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("policy_registration.json", "policy_report.json", "P0")):
        raise FileExistsError("Policy updates require a fresh report and stage output directory")
    baseline_dir = getattr(args, "baseline_dir", BASELINE)
    physical = engine.task.physical
    probe = make_physical_env(asset.load_model(), reference, development_starts, num_envs=worlds,
                              device=str(engine.device), seed=args.seed + 611, horizon=HORIZON + 1)
    accounting = _accounting()
    starting_steps = engine.sim_steps
    original_starts = physical.starts.clone()
    original_ranges = engine.buffer.training_reference_ranges
    original_collection = getattr(engine.task, "collection_action", None)
    report = dict(status="BLOCKED", trained_actor=False, **gate_identity, plan=dict(plan),
                  training_rollout_horizon=V1E_ENV_HORIZON, training_start_pool=training_starts.tolist(),
                  development_start_pool=development_starts.tolist(), training_ranges=ranges["train"],
                  physical_rows_per_actor_update=PHYSICAL_STEPS, world_model_minibatches_per_actor_update=WM_BATCHES,
                  historical_sim_steps=starting_steps, stages=[], accounting=accounting)
    write_json(output / "policy_registration.json", report)
    trusted = None
    journal = None
    started_actor = False
    try:
        engine.buffer.restrict_training_reference_ranges(ranges["train"])
        data, contact_base = _contact_development(engine, args, manifest)
        watch_base = _watchdog(engine, probe, accounting, args.seed + 621)
        report.update(development_before=contact_base, watchdog_before=watch_base)
        baseline = _evaluate_native(engine, asset, reference, starts, output / "native_before", accounting, baseline_dir)
        baseline_check = _native_accepts(baseline, baseline)
        report["native_before"] = baseline
        if not (contact_base["passed"] and watch_base["passed"] and baseline_check["pass_"]):
            report["reason"] = "PPO6000 warm-start or qualified WM did not reproduce the promotion preconditions"
            report["native_before_checks"] = baseline_check
            return report

        trusted = bind_outputs(output, "policy_origin", engine, scene, accounting)
        report["critic_warmup"] = _warm_critic(engine, output, accounting, args.seed + 641, critic_batches)
        trusted = bind_outputs(output, "policy_critic_warmed", engine, scene, accounting)
        physical.starts = torch.as_tensor(training_starts, device=physical.device, dtype=torch.long)
        engine.task.collection_action = None
        engine.env.behavior_id.fill_(-1)
        engine.obs = engine.env.reset()[0]["policy"]
        previous = 0
        from .contact_repair import development_evaluation
        for name, target in plan:
            phase_output = output / name
            phase_output.mkdir()
            phase = dict(name=name, cumulative_target=target, before_actor_updates=previous,
                         watchdog=[], native=None, promoted=False)
            report["stages"].append(phase)
            journal = _ReplayJournal(engine.buffer)
            failure = None
            for update in range(previous + 1, target + 1):
                started_actor = True
                changes = advance_policy(engine, output, accounting, 1)
                log_event(output, "policy_actual_parameter_change", stage=name, cumulative_actor_update=update, **changes)
                journal.before_collection(PHYSICAL_STEPS)
                accounting["online_attempted_controls"] += engine.env.num_envs * PHYSICAL_STEPS
                collect(engine, output, accounting, PHYSICAL_STEPS, key="online_physical_transitions")
                rows = _online_rows(engine.buffer, PHYSICAL_STEPS)
                measured = engine.buffer.data
                if any(bool(measured[channel][rows].any()) for channel in ("numerical_failure", "solver_overflow")):
                    failure = "online_physical_solver_failure_or_overflow"
                    break
                train_world_model(engine, output, accounting, WM_BATCHES, phase="policy_online_wm")
                if (update - previous) % interval == 0 or update == target:
                    watch = _watchdog(engine, probe, accounting, args.seed + 621, watch_base)
                    phase["watchdog"].append(dict(cumulative_actor_update=update, **watch))
                    if not watch["passed"]:
                        failure = "development_watchdog_regression"
                        break

            native = _evaluate_native(engine, asset, reference, starts, phase_output / "native", accounting, baseline_dir)
            phase["native"] = native
            phase["native_checks"] = _native_accepts(native, baseline)
            dev = development_evaluation(engine, data, ordinary=False)
            phase["contact_development"] = dev
            if not (dev["prediction"]["horizons"][str(HORIZON)]["pass"]
                    and dev["gradient"]["horizons"][str(HORIZON)]["pass"]):
                failure = failure or "contact_development_regression"
            if not phase["native_checks"]["pass_"]:
                failure = failure or "independent_native_regression"
            phase.update(actual_cumulative_actor_updates=accounting["actor_updates"], reason=failure)
            if failure is not None:
                _restore_trusted(engine, trusted, journal)
                journal = None
                report.update(status="FAIL", reason=failure, rolled_back=True)
                break
            trusted = bind_outputs(phase_output, "policy_trusted", engine, scene, accounting)
            journal = None
            previous = target
            phase["promoted"] = True
            report.update(status="PASS", trusted_actor_updates=previous)
            write_json(output / "policy_progress.json", report)
    except (RuntimeError, ValueError, FloatingPointError, OSError) as error:
        if trusted is not None:
            _restore_trusted(engine, trusted, journal)
        report.update(status="FAIL" if started_actor else "BLOCKED", reason=str(error), rolled_back=trusted is not None)
    finally:
        physical.starts = original_starts
        engine.task.collection_action = original_collection
        engine.buffer.training_reference_ranges = original_ranges
        engine.buffer.pools.clear()
        report.update(trained_actor=bool(accounting["actor_updates"]), actor_update_attempted=started_actor,
                      selected_checkpoint=str(trusted if trusted is not None else args.checkpoint),
                      trusted_actor_updates=report.get("trusted_actor_updates", 0),
                      retained_new_sim_steps=engine.sim_steps - starting_steps)
        write_json(output / "policy_report.json", report)
    return report
