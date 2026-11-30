"""Compare actual and imagined closed-loop outcomes on identical C0 starts."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import torch

from ..p02.model import RobotModel
from ..v1.learning.adapter import Actor
from ..v1.learning.qualification import REPORT_STEPS, geometry_errors, scalar_metrics
from ..v1.learning.train import json_file
from ..v1.task import HISTORY
from ..v1.task.physics import ServoProfile, signature
from ..v1.task.safety import Stop
from ..v1.task.warp import WarpServo
from .formal_c0_comparison import checkpoints, select_sources
from .formal_catalog import load_catalog, read_json
from .formal_learning import FormalImagination
from .formal_physics import NativeSampledGeometry, SampledProjection, add_simulation_tolerance_argument
from .formal_task import FormalResidualTask
from .formal_train import sha


@torch.no_grad()
def compare_closed_loop(task, catalog, starts, actor, wm, *, sampled_admission=False, horizon=8):
    terminal = torch.zeros(len(starts), dtype=torch.bool, device=starts.device)
    real_prefix = ~terminal
    initial = catalog.target(starts)
    q = initial.nominal
    task.reset(torch.arange(len(starts), device=starts.device), q, torch.zeros_like(q))
    obs = task.observe(initial)
    simulation = SimpleNamespace(task=task, device=starts.device, num_envs=len(starts), catalog=catalog,
                                 cursor=starts, episode_remaining=catalog.remaining[starts])
    adapter = FormalImagination(simulation, evidence={}, gate=None)
    estimate, memory, auxiliary = adapter.read()
    memory = adapter.decode_memory(adapter.encode_memory(memory))
    history = obs.reshape(len(starts), HISTORY, task.builder.frame_dim)
    context = task.sim_context
    actual_reward = estimate.new_zeros(len(starts))
    model_reward = torch.zeros_like(actual_reward)
    alive = torch.ones_like(actual_reward)
    weights = 0.
    saturation = torch.zeros_like(actual_reward)
    attempted = torch.zeros_like(actual_reward)
    signed_depth = torch.zeros_like(actual_reward)
    warp_depth = torch.zeros_like(actual_reward)
    actual_holds = torch.zeros_like(terminal)
    imagined_holds = torch.zeros_like(terminal)
    actual_event_union = torch.zeros_like(terminal, dtype=torch.int32)
    diagnostics = {}
    scored_steps = {*REPORT_STEPS, horizon}
    for step in range(horizon):
        active = ~terminal
        real_action = actor(obs)
        tr = task.step(real_action)
        terminal = terminal | tr.terminated
        real_prefix &= tr.valid & tr.full_step
        actual_holds |= active & tr.fallback
        actual_event_union |= torch.where(active, tr.events, 0)
        physical = tr.substeps > 0
        signed_depth = torch.maximum(signed_depth, torch.where(
            physical, -tr.minimum_gap_m, 0.).nan_to_num())
        warp_depth = torch.maximum(warp_depth, torch.where(
            physical, tr.contact_depth_m, 0.).nan_to_num())
        gamma = .99 ** step
        actual_reward += gamma * tr.reward
        saturation += active & real_action.abs().amax(-1).ge(.98)
        attempted += active
        weights += gamma

        desired_observation = adapter.observation_from_history(history, memory)
        action = actor(desired_observation)
        command, effective = adapter.control_target(action, memory)
        if sampled_admission:
            intent = adapter.current_goal(memory)
            decision = task.guard.decide(action, intent.nominal, memory["command"], estimate[:, :54],
                                         auxiliary, memory["alive"], intent.nominal_valid[:, 0], task.open_axes)
            command = decision.issued
            effective = adapter.profile.applied_interval(auxiliary, command).mean(1)
            imagined_holds |= memory["alive"] & decision.fallback
        future, predicted = wm(estimate, effective, adapter.dynamics(estimate, context, auxiliary))
        torque = adapter.torque(estimate, effective, context)
        score, geom, _ = adapter.reward(future, memory, action, command, predicted[:, :13].sigmoid(), torque, soft=True)
        if sampled_admission:
            score = torch.where(decision.fallback | decision.hard_stop, 0., score)
        model_reward += gamma * alive * score
        alive *= 1 - adapter.termination(future, memory)
        updated = adapter.advance_memory(future, memory, action, command, geom, None)
        if sampled_admission:
            alive *= (~decision.hard_stop)
            updated["alive"] &= ~decision.hard_stop
        estimate, auxiliary = adapter.imagine_push(future, updated, auxiliary)
        memory = updated
        history = torch.cat((history[:, 1:], adapter.policy_observation(estimate, memory, auxiliary)[:, None]), dim=1)
        if step + 1 in scored_steps:
            scores = geometry_errors(task.geometry, estimate, tr.x1_pre_reset, tr.goal.pinch_active)
            allowed = real_prefix & memory["alive"]
            finite = torch.isfinite(estimate).all(-1)
            gap = ((model_reward - actual_reward) / weights).clamp_min(0)
            diagnostics[str(step + 1)] = {
                "planned_starts": len(starts), "both_completed": int(allowed.sum()),
                "actual_failures": int(terminal.sum()), "actual_incomplete_prefixes": int((~real_prefix).sum()),
                "actual_hold_prefixes": int(actual_holds.sum()), "imagined_hold_prefixes": int(imagined_holds.sum()),
                "actual_event_lanes": {code.name: int((actual_event_union & code).count_nonzero()) for code in Stop},
                "actual_max_signed_penetration_mm": float(signed_depth.max() * 1000.),
                "actual_max_warp_contact_penetration_mm": float(warp_depth.max() * 1000.),
                "model_failures": int((alive == 0).sum()),
                "nonfinite_model_states": int((~finite).sum()),
                "saturation_interval_fraction": float(saturation.sum() / attempted.sum().clamp_min(1)),
                "optimistic_reward_gap": scalar_metrics(gap),
                "optimistic_gap_complete_real_prefix": scalar_metrics(gap[real_prefix]),
                "optimistic_gap_interrupted_real_prefix": scalar_metrics(gap[~real_prefix]),
                "prediction": {key: scalar_metrics(value[allowed & finite]) for key, value in scores.items()},
            }
        if step + 1 < horizon:
            obs = task.observe(catalog.target(starts + step + 1))
    return diagnostics


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("model", "catalog", "library", "output", "checkpoint"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--sampled-imagination-admission", action="store_true")
    add_simulation_tolerance_argument(cli)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    provenance = read_json(args.catalog / "manifest.json")
    roots = sorted(r["root"] for r in provenance["roots"] if r["frozen_five_frames"] >= 1000)[-2:]
    catalog, metadata = load_catalog(args.catalog, "cuda:0", split="Train", holdout_roots=roots)
    robot = RobotModel(args.model)
    profile = ServoProfile()
    if signature(robot, profile)["sha256"] != metadata["servo_signature_sha256"]:
        raise ValueError("Wrong signed Servo profile")
    starts = select_sources(catalog, 128)
    guard = SampledProjection(robot, "cuda:0", NativeSampledGeometry(robot, args.library, args.workers),
                              max_penetration_mm=args.max_penetration_mm)
    task = FormalResidualTask(robot, WarpServo(robot, len(starts), profile), guard, calibration=metadata["calibration"])
    _, _, digest, evidence, wm = next(checkpoints([args.checkpoint], robot, task))
    if evidence["train_catalog"] != sha(args.catalog / "manifest.json") or evidence["train_wm_holdout"] != roots:
        raise ValueError("Checkpoint uses a different holdout scope")
    payload = torch.load(args.checkpoint, map_location="cuda:0", weights_only=False)
    actor = Actor(task.builder.frame_dim * HISTORY).cuda().eval()
    actor.load_state_dict(payload["modules"]["actor"])
    rows = compare_closed_loop(task, catalog, starts, actor, wm, sampled_admission=args.sampled_imagination_admission)
    fits = all(
        row["optimistic_reward_gap"] and row["optimistic_reward_gap"]["p95"] <= .10
        and row["nonfinite_model_states"] == 0 for row in rows.values()
    )
    json_file(args.output, {
        "scope": "C0_BASE_POLICY_WORLD_MODEL_CLOSED_LOOP_DIAGNOSTIC",
        "max_penetration_mm": args.max_penetration_mm,
        "uses_exact_sampled_command_admission_inside_imagination": args.sampled_imagination_admission,
        "checkpoint_sha256": digest, "holdout_roots": roots, "reward_gap_gate_pass": fits,
        "by_horizon": rows, "trained_actor_watchdog_qualified": False,
    })


if __name__ == "__main__":
    main()
