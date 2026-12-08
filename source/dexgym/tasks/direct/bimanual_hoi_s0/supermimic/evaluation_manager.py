"""Evaluate a frozen online policy and model on newly solved 1g episodes."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from dexgym.algorithms.supermimic.dex_reference.config import SuperMimicConfig
from dexgym.algorithms.supermimic.dex_reference.networks import FailureHead

from ..mdp import ActionScales, RewardConfig, TerminationConfig, termination_from_dict
from ..physics.contract import Layout
from ..ppo_evaluate import distribution, kinematic_trace
from ..ppo_render import MovieRenderer, stack
from ..reference.cube1 import _fk, load_cube1_reference
from .adaptive_reset import enable_full_reference
from .codec import COMMAND_DIM, DELTA_SLICES, STATE_DIM, STATE_SLICES, StateCodec
from .config import R0_REWARD, make_physical_env
from .contact_repair import identity, open_scene
from .evaluate import evaluate_actor, write_json
from .online_dynamics import OnlineDynamics, has_contact_head, prediction_metrics
from .online_observation import OnlineActor
from .physical_snapshot import capture_snapshot, restore_snapshot
from .replay import PhysicalReplayEnv
from .s0_evaluation import evaluate_trace
from .task_adapter import CubeTask
from .train import module_hash


HORIZONS = (1, 2, 4, 8, 16)
WARP_CASES = 24
WINDOW_STRIDE = 8


class _NativePolicy(torch.nn.Module):
    """Expose the scratch tensor actor to the existing Native evaluator."""

    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, observation):
        obs = observation["policy"]
        if isinstance(self.actor, OnlineActor):
            return self.actor.simulation_action(obs)
        return self.actor(obs)


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _provenance(reference, actor, *, iteration, reward, wm=None):
    repo = Path(__file__).resolve().parents[6]

    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    return dict(git_commit=git("rev-parse", "HEAD"), tracked_worktree_status=git("status", "--porcelain", "-uno").splitlines(),
                evaluator_sha256=_digest(Path(__file__)), iteration=iteration, reference_sha256=reference.sha256,
                actor_state_sha256=module_hash(actor), wm_state_sha256=module_hash(wm) if wm is not None else None,
                r0_reward=asdict(R0_REWARD), current_task_reward=asdict(reward), torch=str(torch.__version__))


def _baseline_archive():
    repo = Path(__file__).resolve().parents[6]
    archive = repo / "docs/bimanual_hoi_s0/v1d/evidence/cube1_formal_seed49_06000"
    evidence = archive / "evaluation/update_06000"
    ledger = archive / "sha256.json"
    paths = [evidence / name for name in ("native_replay.json", "native_full_ppo.npz")]
    if not ledger.exists() or not all(path.exists() for path in paths):
        return None
    expected = json.loads(ledger.read_text(encoding="utf-8"))
    for path in paths:
        if expected.get(path.relative_to(repo).as_posix()) != _digest(path):
            raise ValueError(f"Invalid frozen PPO6000 evidence hash for {path.name}")
    return evidence


def _frames(starts, num_states, worlds):
    qualified = np.unique(starts[(starts >= 0) & (starts < num_states - 1)])
    if not len(qualified) or qualified[0] != 0:
        raise ValueError("Fixed-start evaluation requires a qualified frame zero")
    return qualified[np.linspace(0, len(qualified) - 1, min(worlds, len(qualified)), dtype=int)]


@torch.no_grad()
def _collect_warp(asset, reference, starts, policy, reward, device, *, max_steps=None,
                  termination_config=TerminationConfig(), action_config=ActionScales()):
    frames = _frames(starts, reference.num_states, WARP_CASES)
    env = make_physical_env(asset.load_model(), reference, starts, num_envs=len(frames), device=str(device),
                            reward_config=reward, termination_config=termination_config, action_config=action_config)
    enable_full_reference(env)
    observation = env.reset(frames=frames)
    replay_env = PhysicalReplayEnv(env)
    task = CubeTask(env)
    initial = task.read()
    active = torch.ones(len(frames), dtype=torch.bool, device=device)
    rows = []
    steps = reference.control_intervals if max_steps is None else min(reference.control_intervals, max_steps)
    for _ in range(steps):
        x, _, auxiliary = task.read()
        action = policy(observation)
        result, rewards, terminated, truncated, _ = replay_env.step(action)
        cap = replay_env.transition
        data = cap["replay_fields"]
        command_error = (cap["u"] - cap["c"]).abs().amax(-1)
        matched = torch.isfinite(command_error) & (command_error <= 2.e-5)
        valid = active & cap["valid"] & matched & torch.isfinite(x).all(-1) & torch.isfinite(auxiliary).all(-1)
        rows.append(dict(
            x=x, x1=cap["x1"], u=cap["c"], applied=cap["u"], aux=auxiliary, valid=valid, active=active,
            reward=rewards, bounded_action=data["bounded_action"], raw_action=action,
            contact_fraction=data["contact_fraction"], penetration_m=data["penetration_m"],
            peak_normal_force=data["peak_normal_force"], physical_substeps=data["physical_substeps"],
            frame=data["reference_cursor"], next_frame=data["next_reference_cursor"], full_step=cap["full_step"],
            terminated=terminated, truncated=truncated, reference_end=data["reference_end"],
            command_infeasible=data["command_infeasible"], command_mismatch=~matched,
            numerical_failure=data["numerical_failure"], overflow=data["solver_overflow"],
            task_failure=data["task_failure"], dropped=data["dropped"],
        ))
        observation = result["policy"]
        active = active & ~(terminated | truncated)
        # Each lane's first evaluation episode ends at its own boundary. The
        # fixed Warp batch may still solve its reset episodes for other lanes.
        if not bool(active.any()):
            break
    return frames, {key: torch.stack([row[key] for row in rows]) for key in rows[0]}, task, initial


def _prediction_windows(real):
    # Keep valid short prefixes even when the first physical episode ends inside H16.
    starts = real["valid"][::WINDOW_STRIDE].nonzero()
    if not len(starts):
        return None
    ticks = starts[:, 0, None] * WINDOW_STRIDE + torch.arange(max(HORIZONS), device=starts.device)
    last = len(real["x"]) - 1
    safe_ticks = ticks.clamp(max=last)
    lanes = starts[:, 1, None]
    fields = {name: real[name][safe_ticks, lanes] for name in ("x", "x1", "u", "aux", "full_step")}
    fields.update(mask=real["valid"][safe_ticks, lanes] & (ticks <= last), env=starts[:, 1])
    return fields


@torch.no_grad()
def _return_gap(engine, task, initial, real, policy):
    """Free-running H16 policy contrast from the same true starting state."""
    state, memory, auxiliary = initial
    cfg = engine.cfg
    count = len(state)
    alive = torch.ones(count, dtype=torch.bool, device=state.device)
    finite = alive.clone()
    real_finite = alive.clone()
    survival = state.new_ones(count)
    imagined_returns = state.new_zeros(count)
    physical_returns = state.new_zeros(count)
    use_failure = cfg.failure_head and engine.iteration >= cfg.wm_only_iters + cfg.failure_warmup_iters
    for tick in range(cfg.horizon):
        action = policy(task.policy_observation(state, memory, auxiliary))
        goal = task.current_goal(memory)
        decoded = task.decode(action, memory, goal=goal)
        issued = task.commands.encode(decoded.issued)
        next_state = engine.wm(state, issued, auxiliary, task.simulator_context)
        valid_next = torch.isfinite(next_state).all(-1)
        next_state = torch.where((alive & valid_next)[:, None], next_state, state)
        outcome = task.evaluate_transition(next_state, memory, decoded, goal=goal, previous=task.codec.decode(state))
        scores = outcome.scores.total
        model_finite = valid_next & torch.isfinite(scores)
        finite &= ~alive | model_finite
        discount = cfg.gamma ** tick
        imagined_returns += discount * survival * torch.where(alive & model_finite, scores, 0.)
        if tick < len(real["active"]):
            good = (real["full_step"][tick] & ~real["numerical_failure"][tick] & ~real["overflow"][tick]
                    & torch.isfinite(real["reward"][tick]))
            real_finite &= ~real["active"][tick] | good
            physical_returns += discount * torch.where(real["active"][tick] & good, real["reward"][tick], 0.)
        if use_failure:
            failure = engine.fail_head(engine.fail_head.features(state, issued)).sigmoid()
            finite &= ~alive | torch.isfinite(failure)
            survival *= 1. - failure.nan_to_num().clamp(max=cfg.failure_clip)
        advanced = task.advance_memory(next_state, memory, action, issued, outcome, None)
        memory = {key: torch.where(alive.view(-1, *([1] * (value.ndim - 1))), advanced[key], value)
                  for key, value in memory.items()}
        auxiliary = task.auxiliary(memory)
        state = next_state
        alive = alive & ~outcome.transition.done & model_finite
        survival *= alive
    comparable = finite & real_finite
    gaps = (imagined_returns - physical_returns)[comparable]
    return dict(horizon=cfg.horizon, matched_finite_cases=int(comparable.sum()), total_cases=count,
                model_nonfinite_cases=int((~finite).sum()), physical_invalid_cases=int((~real_finite).sum()),
                failure_head_enabled=bool(use_failure),
                real_discounted_return=float(physical_returns[comparable].mean()) if len(gaps) else None,
                imagined_discounted_return=float(imagined_returns[comparable].mean()) if len(gaps) else None,
                absolute_gap_p95=float(gaps.abs().quantile(.95)) if len(gaps) else None,
                optimistic_gap_p95=float(gaps.relu().quantile(.95)) if len(gaps) else None,
                imagined_survival=float(survival[finite].mean()) if bool(finite.any()) else None,
                real_survival=float((~((real["terminated"] | real["truncated"])
                                       & real["active"])[:cfg.horizon].any(0)).float().mean()))


def _warp_report(frames, real, reference):
    cases = []
    for lane, frame in enumerate(frames):
        active = real["active"][:, lane]
        solved = active & real["full_step"][:, lane]
        valid = real["valid"][:, lane]
        state = real["x1"][valid, lane]
        goals = reference.object_pose_ref[real["next_frame"][valid, lane]]
        position = np.linalg.norm(state[:, STATE_SLICES["object_position"]] - goals[:, :3], axis=-1)
        rotations = state[:, STATE_SLICES["object_rotation"]].reshape(-1, 3, 3)
        angle = ((Rotation.from_matrix(rotations) * Rotation.from_quat(goals[:, 3:]).inv()).magnitude()
                 if len(goals) else np.empty(0))
        stopped = np.flatnonzero(active & (real["terminated"][:, lane] | real["truncated"][:, lane]))
        stop_flags = ("overflow", "numerical_failure", "command_infeasible", "dropped", "task_failure",
                      "reference_end", "truncated")
        reasons = [name for name in stop_flags if len(stopped) and real[name][stopped[0], lane]]
        if len(stopped) and not real["full_step"][stopped[0], lane]:
            reasons.append("partial_physical_interval")
        loaded = (real["contact_fraction"][valid, lane].reshape(-1, 2, 6) > 0).any(-1)
        planned = reference.control_intervals - int(frame)
        cases.append(dict(start_frame=int(frame), planned_control_intervals=planned,
                          observed_control_intervals=int(solved.sum()), valid_dynamics_intervals=int(valid.sum()),
                          complete=bool(int(solved.sum()) == planned and reasons == ["reference_end"]),
                          terminal_reasons=reasons, position_mm=distribution(1000. * position),
                          rotation_deg=distribution(np.rad2deg(angle)),
                          loaded_control_fractions=dict(left=float(loaded[:, 0].mean()) if len(loaded) else None,
                                                        right=float(loaded[:, 1].mean()) if len(loaded) else None,
                                                        both=float(loaded.all(-1).mean()) if len(loaded) else None)))
    return dict(backend="MuJoCo Warp", gravity_g=1., fixed_start_count=len(cases),
                complete_cases=sum(case["complete"] for case in cases), cases=cases,
                lanes_per_control=len(frames), measured_control_calls=len(real["active"]),
                total_solver_substeps=int(real["physical_substeps"].sum()),
                first_episode_solver_substeps=int(real["physical_substeps"][real["active"]].sum()),
                first_episode_attempted_controls=int(real["active"].sum()),
                first_episode_command_mismatches=int((real["active"] & real["command_mismatch"]).sum()))


def _pulse_scores(physical, predicted, repeat, mask, floors):
    output = {}
    for quantity, floor in zip(("object_position", "object_rotation"), floors, strict=True):
        columns = DELTA_SLICES[quantity]
        true = physical[:, columns]
        model = predicted[:, columns]
        noise = repeat[:, columns].norm(dim=-1)
        magnitudes = true.norm(dim=-1)
        detectable = mask & (magnitudes > torch.maximum(4. * noise, noise.new_tensor(floor)))
        usable = detectable & torch.isfinite(model).all(-1)
        cosines = torch.nn.functional.cosine_similarity(model[usable], true[usable], dim=-1)
        output[quantity] = dict(detectable=int(detectable.sum()), finite_prediction=int(usable.sum()),
                                median_cosine=float(cosines.median()) if len(cosines) else None,
                                same_direction=int((cosines > 0).sum()),
                                response_median_si=float(magnitudes[detectable].median()) if bool(detectable.any()) else None,
                                repeat_noise_max_si=float(noise[mask].max()) if bool(mask.any()) else None,
                                magnitude_ratio_median=float((model[usable].norm(dim=-1) / magnitudes[usable]).median())
                                if bool(usable.any()) else None)
    return output


@torch.no_grad()
def _action_response(asset, reference, starts, engine, policy, output):
    """Matched first-action probes on separate warmed Warp lanes."""
    warmup, span, epsilon = 6, max(HORIZONS), .05
    frames = _frames(starts[starts + warmup + span < reference.num_states - 1], reference.num_states, 4)
    env = make_physical_env(asset.load_model(), reference, starts, num_envs=len(frames), device=str(engine.device),
                            reward_config=engine.task.reward_config,
                            termination_config=engine.task.physical.config.termination)
    enable_full_reference(env)
    obs = env.reset(frames=frames)
    wrapped = PhysicalReplayEnv(env)
    task = CubeTask(env)
    active = torch.ones(len(frames), dtype=torch.bool, device=engine.device)
    substeps = torch.zeros((), dtype=torch.long, device=engine.device)
    for _ in range(warmup):
        result, _, terminated, truncated, _ = wrapped.step(policy(obs))
        obs = result["policy"]
        cap = wrapped.transition
        substeps += cap["replay_fields"]["physical_substeps"].sum()
        active &= cap["valid"] & ~(terminated | truncated)
    initial, _, auxiliary = task.read()
    checkpoint = capture_snapshot(env)

    def execute(actions=None, pulse=None):
        observation = restore_snapshot(env, checkpoint)
        eligible = active.clone()
        rows = []
        for tick in range(span):
            action = policy(observation) if actions is None else actions[tick]
            if tick == 0 and pulse is not None:
                action = action + pulse
            result, _, terminated, truncated, _ = wrapped.step(action)
            observation = result["policy"]
            measured = wrapped.transition
            evidence = measured["replay_fields"]
            matched = (measured["c"] - measured["u"]).abs().amax(-1) <= 2.e-5
            eligible = eligible & measured["valid"] & matched & ~evidence["command_infeasible"]
            load = (evidence["contact_fraction"].unflatten(-1, (2, 6)) > 0).any(-1)
            rows.append(dict(raw=action, x1=measured["x1"], u=measured["c"], valid=eligible,
                             load=load, substeps=evidence["physical_substeps"]))
            eligible = eligible & ~(terminated | truncated)
        return {key: torch.stack([row[key] for row in rows]) for key in rows[0]}

    def predict(tape):
        x, prior_wrist = initial, auxiliary
        result = []
        for issued, valid in zip(tape["u"], tape["valid"], strict=True):
            u = torch.where(valid[:, None], issued, torch.cat((x[:, :40], prior_wrist), -1))
            x = engine.wm(x, u, prior_wrist, task.simulator_context)
            prior_wrist = task.replay_auxiliary(prior_wrist, u)
            result.append(x)
        return torch.stack(result)

    center = execute()
    repeat = execute(center["raw"])
    repeat_delta = StateCodec.difference(center["x1"], repeat["x1"])
    repeat_commands = ((center["u"] - repeat["u"]).abs().amax(-1) <= 2.e-5).long().cummin(dim=0).values.bool()
    substeps += center["substeps"].sum() + repeat["substeps"].sum()
    axes = {"left_thumb": 1, "right_thumb": 21, "left_wrist_x": 40, "right_wrist_x": 43,
            "left_wrist_roll": 46, "right_wrist_roll": 49}
    evidence = {"frames": frames, "center_x1": center["x1"], "repeat_x1": repeat["x1"],
                "center_u": center["u"], "repeat_u": repeat["u"], "initial_x": initial, "initial_aux": auxiliary}
    scores = {}
    for name, axis in axes.items():
        pulse = initial.new_zeros(ACTION_DIM)
        pulse[axis] = epsilon
        plus, minus = execute(center["raw"], pulse), execute(center["raw"], -pulse)
        substeps += plus["substeps"].sum() + minus["substeps"].sum()
        physical = StateCodec.difference(minus["x1"], plus["x1"])
        model = StateCodec.difference(predict(minus), predict(plus))
        excited = (plus["u"][0] - minus["u"][0]).abs().amax(-1) > 2.e-5
        valid = plus["valid"] & minus["valid"] & center["valid"] & repeat["valid"] & repeat_commands
        same_contact = (plus["load"] == minus["load"]).all(-1).long().cummin(dim=0).values.bool()
        rows = {}
        for horizon in HORIZONS:
            i = horizon - 1
            mask = valid[i] & excited
            rows[f"h{horizon}"] = dict(matched_excited_cases=int(mask.sum()),
                                       differing_loaded_mode_cases=int((mask & ~same_contact[i]).sum()),
                                       **_pulse_scores(physical[i], model[i], repeat_delta[i], mask, (1.e-5, .001)))
        scores[name] = dict(action_axis=axis, responses=rows)
        evidence.update({f"{name}_physical_delta": physical, f"{name}_model_delta": model,
                         f"{name}_valid": valid, f"{name}_excited": excited, f"{name}_same_contact": same_contact,
                         f"{name}_plus_issued": plus["u"], f"{name}_minus_issued": minus["u"]})
    raw = output / "warp_action_response.npz"
    np.savez_compressed(raw, **{name: value.cpu().numpy() if torch.is_tensor(value) else value
                               for name, value in evidence.items()})
    return dict(status="CURRENT_POLICY_MATCHED_PULSE_DIAGNOSTIC", fixed_frames=frames.tolist(), warmup_controls=warmup,
                warmup_surviving_cases=int(active.sum()), epsilon_normalized=epsilon, max_horizon=span,
                protocol="Symmetric first-action pulse and fixed later policy actions from a shared Warp snapshot",
                interpretation="Open-loop WM receives measured issued commands for each arm. Values compare finite "
                               "responses on six fixed action axes for diagnostics.",
                significance_minimum_si={"position_m": 1.e-5, "rotation_rad": .001, "repeat_noise_multiplier": 4.},
                attempted_physical_intervals=len(frames) * (warmup + span * (2 + 2 * len(axes))),
                actual_solver_substeps=int(substeps), raw_trace=raw.name, raw_sha256=_digest(raw), groups=scores)


def _render(model, reference, trace, output, iteration):
    target = kinematic_trace(reference, 0, reference.control_intervals)
    movie = output / "full_episode.mp4"
    renderer = MovieRenderer(model, np.median(target["actual_object_pose"][:, :3], axis=0))
    try:
        with TemporaryDirectory(dir=output) as directory:
            temporary = Path(directory)
            reference_video, physical_video = temporary / "reference.mp4", temporary / "physical.mp4"
            renderer.render(target, reference_video, "Cube1 kinematic reference")
            clock = renderer.render(trace, physical_video, f"V1-F {iteration} | Native MuJoCo 1g execution")
            comparison = temporary / movie.name
            stack([reference_video, physical_video], comparison, f"Cube1 V1-F {iteration} physical evaluation")
            comparison.replace(movie)
    finally:
        renderer.close()
    return {"path": movie.name, "sha256": _digest(movie), "bytes": movie.stat().st_size, **clock}


def _render_job(library, output, iteration):
    """Start a separate process because OpenGL driver faults can terminate Python."""
    output = output.resolve()
    library = Path(library).resolve()
    manifest_path = output / "video_manifest.json"
    trace = output / "native_full_actor.npz"
    trace_sha256 = _digest(trace)
    if manifest_path.exists():
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (current["status"] == "RENDERED" and current["trace_sha256"] == trace_sha256
                and (output / current["path"]).is_file() and _digest(output / current["path"]) == current["sha256"]):
            return current
    command = [sys.executable, "-m", "dexgym.tasks.direct.bimanual_hoi_s0.supermimic.evaluation_manager",
               "--render-only", "--library", str(library), "--output", str(output), "--trace", str(trace),
               "--iteration", str(iteration)]
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(path for path in sys.path if path))
    log = output / "render.log"
    failure = dict(status="RENDER_FAILED", log=log.name, trace_sha256=trace_sha256)
    try:
        with log.open("ab") as stream:
            result = subprocess.run(command, env=environment, stdin=subprocess.DEVNULL, stdout=stream,
                                    stderr=subprocess.STDOUT, check=False)
        if result.returncode == 0 and manifest_path.exists():
            completed = json.loads(manifest_path.read_text(encoding="utf-8"))
            if completed["status"] == "RENDERED" and completed["trace_sha256"] == trace_sha256:
                return completed
        failure["renderer_exit_code"] = result.returncode
    except OSError as error:
        failure["renderer_error"] = str(error)
    write_json(manifest_path, failure)
    return failure


def _render_saved_trace(args):
    if os.name == "posix":
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    args.output.mkdir(parents=True, exist_ok=True)
    _, model, reference, _ = open_scene(args)
    trace_path = args.trace if args.trace is not None else args.output / "native_full_actor.npz"
    with np.load(trace_path, allow_pickle=False) as saved:
        trace = dict(saved)
    if not np.array_equal(trace["trace_reference_indices"], np.arange(reference.num_states)):
        raise ValueError("Full video requires a frame-zero trace on the whole Cube1 schedule")
    manifest = dict(status="RENDERED", trace_sha256=_digest(trace_path),
                    **_render(model, reference, trace, args.output, args.iteration))
    write_json(args.output / "video_manifest.json", manifest)
    evaluation = args.output / "evaluation.json"
    if evaluation.exists():
        report = json.loads(evaluation.read_text(encoding="utf-8"))
        report["full_episode_video"] = manifest
        write_json(evaluation, report)
    review = args.output / "review.json"
    if review.exists():
        summary = json.loads(review.read_text(encoding="utf-8"))
        summary["video_status"] = "RENDERED"
        write_json(review, summary)


def _review(native, warp, world, iteration):
    full = native["full"]
    failed = full["failure"] or {}
    if failed.get("numerical_failure") or failed.get("overflow"):
        issue = "physical_solver_failure"
    elif failed.get("command_infeasible"):
        issue = "command_infeasible"
    elif full["unexpected_drops"]:
        issue = "object_drop"
    elif not full["complete"]:
        issue = "early_tracking_or_contact_failure"
    elif not full["tracking_gate_pass"]:
        issue = "full_motion_tracking_error"
    else:
        issue = "full_motion_tracking_gate_pass"
    quality = full.get("physical_quality", {})
    motion = full.get("observed_time_metrics") or {}
    object_error = motion.get("object", {})
    hypothesis = None
    if full["complete"] and full["tracking_gate_pass"] and (quality.get("excess_rotation_ratio") or 0.) > .25:
        hypothesis = {"candidate": "F-R0", "change": "angular_velocity_rad_s 5.0 to 4.0",
                      "primary_metric": "reference-matched excess object rotation",
                      "retain_checks": ["Native full motion", "pose RMSE and P95", "hand-object penetration", "drop count"],
                      "design_decision": "A matched training control is needed before changing the main run"}
    return dict(iteration=iteration, design_decision="RETAIN_CURRENT_TASK", primary_observation=issue,
                native_completed=full["complete"], native_qualified=full["qualified_full_motion"],
                native_observed_control_intervals=full["observed_control_intervals"],
                native_object_position_mm=object_error.get("position_mm"), native_object_rotation_deg=object_error.get("rotation_deg"),
                native_full_motion_quality=quality, native_failure=full["failure"],
                warp_completed=warp["complete_cases"], warp_fixed_starts=warp["fixed_start_count"],
                next_hypothesis=hypothesis,
                video_status=native["full_episode_video"]["status"],
                horizon16_dynamic_windows=world["prediction"]["h16"]["physical_windows"],
                evaluation_files={"native": "evaluation.json", "warp": "warp_evaluation.json",
                                  "world_model": "world_model_metrics.json", "contact": "contact_metrics.json",
                                  "video_manifest": "video_manifest.json"})


def matched_watchdog(asset, reference, starts, engine):
    """Measure a short, matched H16 real/imagination check on fresh Warp worlds."""
    policy = deepcopy(engine.actor).eval().simulation_action
    frames, real, task, initial = _collect_warp(asset, reference, starts, policy, engine.task.reward_config,
                                                 engine.device, max_steps=engine.cfg.horizon,
                                                 termination_config=engine.task.physical.config.termination,
                                                 action_config=engine.task.physical.config.action)
    report = _return_gap(engine, task, initial, real, policy)
    report.update(fixed_frames=frames.tolist(), total_solver_substeps=int(real["physical_substeps"].sum()),
                  first_episode_solver_substeps=int(real["physical_substeps"][real["active"]].sum()),
                  attempted_physical_intervals=real["active"].numel(),
                  first_episode_physical_intervals=int(real["active"].sum()),
                  physical_drop_cases=int((real["active"] & real["dropped"]).any(0).sum()))
    discount_mass = sum(engine.cfg.gamma ** tick for tick in range(engine.cfg.horizon))
    gap = report["optimistic_gap_p95"]
    score_gap = None if gap is None else gap / discount_mass
    report.update(optimistic_gap_per_discounted_step_p95=score_gap, optimism_limit=.10,
                  compatible=bool(score_gap is not None and score_gap <= .10
                                  and report["matched_finite_cases"] == report["total_cases"]))
    return report


def _json_finite(result):
    if isinstance(result, dict):
        return {name: _json_finite(value) for name, value in result.items()}
    return None if isinstance(result, float) and not np.isfinite(result) else result


def _native_evaluation(asset, model, reference, starts, actor, output, *, termination_config=TerminationConfig()):
    baseline = _baseline_archive()
    native = evaluate_actor(asset, reference, starts, _NativePolicy(actor), R0_REWARD, output,
                            baseline_dir=baseline, termination_config=termination_config)
    native["historical_ppo6000_archive_verified"] = baseline is not None
    with np.load(output / "native_full_actor.npz", allow_pickle=False) as archive:
        trace = dict(archive)
    rewards = np.asarray(trace.get("reward", []), dtype=np.float64)
    finite = np.isfinite(rewards)
    native["frozen_r0_return"] = dict(control_intervals=int(len(rewards)), finite_intervals=int(finite.sum()),
                                      planned_control_intervals=reference.control_intervals, gamma=.99,
                                      observed_sum=float(rewards.sum()) if len(rewards) and finite.all() else None,
                                      observed_discounted_sum=float(rewards @ (.99 ** np.arange(len(rewards))))
                                      if len(rewards) and finite.all() else None,
                                      complete=native["full"]["complete"])
    contact = {"source": "Native MuJoCo 500 Hz load and moment, plus 50 Hz rolling penetration peaks",
               "physical_quality": native["full"].get("physical_quality"), "s0": None}
    if native["full"]["observed_control_intervals"] and not native["full"]["numerical_failure"]:
        points, _ = _fk(Layout(model), trace["actual_finger_q"], trace["actual_wrist_pose"], trace["actual_object_pose"])
        contact["s0"] = evaluate_trace(trace, reference, planned=640, actual_hand_points=points)
    write_json(output / "contact_metrics.json", contact)
    write_json(output / "evaluation.json", native)
    return native


def evaluate_milestone(asset, reference, starts, engine, output, *, library):
    """Run reproducible physical checks without touching the training simulator."""
    since = perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model = asset.load_model()
    selected, _ = load_cube1_reference(library, model)
    if selected.sha256 != reference.sha256 or reference.control_intervals != 640:
        raise ValueError("Milestone evaluation requires the frozen 640-control Cube1 reference")
    reward = engine.task.reward_config
    termination = engine.task.physical.config.termination
    iteration = engine.iteration
    provenance = _provenance(reference, engine.actor, iteration=iteration, reward=reward, wm=engine.wm)
    write_json(output / "provenance.json", provenance)
    native = _native_evaluation(asset, model, reference, starts, engine.actor, output, termination_config=termination)
    policy = deepcopy(engine.actor).eval().simulation_action
    frames, physical, task, initial = _collect_warp(asset, reference, starts, policy, reward, engine.device,
                                                     termination_config=termination)
    windows = _prediction_windows(physical)
    predicted = ({f"h{span}": {"physical_windows": 0} for span in HORIZONS} if windows is None else
                 prediction_metrics(engine.wm, windows, task.simulator_context, horizons=HORIZONS))
    finite_prediction = _json_finite(predicted)
    world = dict(source="fixed-start current-policy Warp first-episode pre-reset states and real issued commands",
                 window_stride_controls=WINDOW_STRIDE, prediction=finite_prediction,
                 all_reported_prediction_errors_finite=predicted == finite_prediction,
                 reward_gap=_return_gap(engine, task, initial, physical, policy),
                 action_response=_action_response(asset, reference, starts, engine, policy, output))
    write_json(output / "world_model_metrics.json", world)
    real = {name: value.cpu().numpy() for name, value in physical.items()}
    np.savez_compressed(output / "warp_physical.npz", starting_frames=frames, **real)
    warp = _warp_report(frames, real, reference)
    write_json(output / "warp_evaluation.json", warp)
    native.update(warp=warp, full_episode_video=_render_job(library, output, iteration),
                  provenance_file="provenance.json",
                  elapsed_wall_seconds=perf_counter() - since)
    write_json(output / "evaluation.json", native)
    review = _review(native, warp, world, iteration)
    write_json(output / "review.json", review)
    return review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--native-only", action="store_true", help="Run a separate CPU replay without loading the WM")
    parser.add_argument("--render-only", action="store_true", help="Render previously captured physical traces")
    parser.add_argument("--trace", type=Path, help="Native full-episode NPZ for --render-only")
    parser.add_argument("--iteration", type=int, help="Checkpoint number to display with --render-only")
    args = parser.parse_args()
    if args.render_only:
        if args.iteration is None:
            parser.error("--render-only requires --iteration")
        _render_saved_trace(args)
        return
    if args.checkpoint is None:
        parser.error("--checkpoint is required for independent physical evaluation")
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    asset, model, reference, starts = open_scene(args)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = payload["engine"]
    if payload["schema"] != 1 or state["task_id"] != "bimanual_hoi_s0_cube1_supermimic_v1f":
        raise ValueError("Expected an online V1-F Cube1 checkpoint")
    reward = RewardConfig(**payload["reward_config"])
    expected = payload["identity"]["physical"]
    termination = termination_from_dict(expected["termination"])
    physics = make_physical_env(model, reference, starts, num_envs=1, device="cpu", reward_config=reward,
                                termination_config=termination)
    enable_full_reference(physics)
    actual = identity(CubeTask(physics), asset, reference, "d0-object-centric-hybrid")
    compare = ("reference_sha256", "scene_sha256", "mesh_sha256", "hand_scene_sha256", "cube_asset_metadata_sha256",
               "control_substeps", "action", "termination", "training_gravity", "physical_horizon")
    if any(expected[name] != actual[name] for name in compare):
        raise ValueError("Independent evaluation scene differs from the checkpoint's physical identity")
    device = torch.device("cpu" if args.native_only else "cuda:0")
    actor = OnlineActor.from_state_dict(state["modules"]["actor"]).to(device).eval()
    iteration = state["iteration"]
    write_json(args.output / "independent_source.json", {"checkpoint_sha256": _digest(args.checkpoint),
               "iteration": iteration, "reference_sha256": reference.sha256,
               "task_version": payload["task_version"], "actor_observation_dim": actor.observation_dim,
               "native_only": args.native_only})
    if args.native_only:
        write_json(args.output / "provenance.json", _provenance(reference, actor, iteration=iteration, reward=reward))
        report = _native_evaluation(asset, model, reference, starts, actor, args.output, termination_config=termination)
        report["full_episode_video"] = _render_job(args.library, args.output, iteration)
        write_json(args.output / "evaluation.json", report)
    else:
        wm = OnlineDynamics(model, device, contact_head=has_contact_head(state["modules"]["wm"])).eval()
        wm.load_state_dict(state["modules"]["wm"])
        fail_head = FailureHead(COMMAND_DIM, STATE_DIM).to(device).eval()
        fail_head.load_state_dict(state["modules"]["fail_head"])
        engine = SimpleNamespace(actor=actor, wm=wm, fail_head=fail_head, device=device, iteration=iteration,
                                  cfg=SuperMimicConfig(**state["config"]),
                                  task=SimpleNamespace(reward_config=reward, physical=physics))
        evaluate_milestone(asset, reference, starts, engine, args.output, library=args.library)


if __name__ == "__main__":
    main()
