"""Evaluate a frozen online policy and model on newly solved 1g episodes."""

from copy import deepcopy
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from ..physics.contract import Layout
from ..ppo_evaluate import distribution, kinematic_trace
from ..ppo_render import MovieRenderer, stack
from ..reference.cube1 import _fk, load_cube1_reference
from .adaptive_reset import enable_full_reference
from .codec import STATE_SLICES
from .config import make_physical_env
from .evaluate import evaluate_actor, write_json
from .online_dynamics import prediction_metrics
from .replay import PhysicalReplayEnv
from .s0_evaluation import evaluate_trace
from .task_adapter import CubeTask


HORIZONS = (1, 2, 4, 8, 16)
WARP_CASES = 24
WINDOW_STRIDE = 8


class _NativePolicy(torch.nn.Module):
    """Expose the scratch tensor actor to the existing Native evaluator."""

    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, observation):
        return self.actor(observation["policy"])


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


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
def _collect_warp(asset, reference, starts, policy, reward, device, *, max_steps=None):
    frames = _frames(starts, reference.num_states, WARP_CASES)
    env = make_physical_env(asset.load_model(), reference, starts, num_envs=len(frames), device=str(device),
                            reward_config=reward)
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
        outcome = task.evaluate_transition(next_state, memory, decoded, goal=goal)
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
    return dict(iteration=iteration, design_decision="RETAIN_CURRENT_TASK", primary_observation=issue,
                native_completed=full["complete"], native_qualified=full["qualified_full_motion"],
                native_observed_control_intervals=full["observed_control_intervals"],
                warp_completed=warp["complete_cases"], warp_fixed_starts=warp["fixed_start_count"],
                horizon16_dynamic_windows=world["prediction"]["h16"]["physical_windows"],
                evaluation_files={"native": "evaluation.json", "warp": "warp_evaluation.json",
                                  "world_model": "world_model_metrics.json", "contact": "contact_metrics.json",
                                  "video": "full_episode.mp4"})


def matched_watchdog(asset, reference, starts, engine):
    """Measure a short, matched H16 real/imagination check on fresh Warp worlds."""
    policy = deepcopy(engine.actor).eval()
    frames, real, task, initial = _collect_warp(asset, reference, starts, policy, engine.task.reward_config,
                                                 engine.device, max_steps=engine.cfg.horizon)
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
    iteration = engine.iteration
    baseline = _baseline_archive()
    native = evaluate_actor(asset, reference, starts, _NativePolicy(engine.actor), reward, output, baseline_dir=baseline)
    with np.load(output / "native_full_actor.npz", allow_pickle=False) as archive:
        trace = dict(archive)
    contact = {"source": "Native MuJoCo 500 Hz load and moment, plus 50 Hz rolling penetration peaks",
               "physical_quality": native["full"].get("physical_quality"), "s0": None}
    if native["full"]["observed_control_intervals"] and not native["full"]["numerical_failure"]:
        points, _ = _fk(Layout(model), trace["actual_finger_q"], trace["actual_wrist_pose"], trace["actual_object_pose"])
        contact["s0"] = evaluate_trace(trace, reference, planned=640, actual_hand_points=points)
    write_json(output / "contact_metrics.json", contact)
    policy = deepcopy(engine.actor).eval()
    frames, physical, task, initial = _collect_warp(asset, reference, starts, policy, reward, engine.device)
    windows = _prediction_windows(physical)
    predicted = ({f"h{span}": {"physical_windows": 0} for span in HORIZONS} if windows is None else
                 prediction_metrics(engine.wm, windows, task.simulator_context, horizons=HORIZONS))
    finite_prediction = _json_finite(predicted)
    world = dict(source="fixed-start current-policy Warp first-episode pre-reset states and real issued commands",
                 window_stride_controls=WINDOW_STRIDE, prediction=finite_prediction,
                 all_reported_prediction_errors_finite=predicted == finite_prediction,
                 reward_gap=_return_gap(engine, task, initial, physical, policy))
    write_json(output / "world_model_metrics.json", world)
    real = {name: value.cpu().numpy() for name, value in physical.items()}
    np.savez_compressed(output / "warp_physical.npz", starting_frames=frames, **real)
    warp = _warp_report(frames, real, reference)
    write_json(output / "warp_evaluation.json", warp)
    native.update(warp=warp, historical_ppo6000_archive_verified=baseline is not None,
                  full_episode_video=_render(model, reference, trace, output, iteration),
                  elapsed_wall_seconds=perf_counter() - since)
    write_json(output / "evaluation.json", native)
    review = _review(native, warp, world, iteration)
    write_json(output / "review.json", review)
    return review
