"""Independent Warp watchdog and reward-only World Model reuse checks."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ..physics.contract import SUBSTEPS
from .codec import wrist_endpoint_errors
from .evaluate import native_case
from .task_adapter import CubeTask


WRIST_LIMITS = dict(position_m=.0005, rotation_rad=.005, linear_velocity_m_s=.06,
                    angular_velocity_rad_s=.25)


@torch.no_grad()
def wrist_parity_report(engine, batch=2048):
    """Verify analytic endpoints on executed Warp transitions before enabling the hybrid model."""
    generator = torch.Generator(device=engine.device).manual_seed(7399)
    w = engine.buffer.sample(batch, 1, split="development", generator=generator)
    task = engine.task
    valid = w["mask"][:, 0].bool() & w["full_step"][:, 0].bool()
    state = w["x"][valid, 0]
    inputs = task.dynamics(state, task.simulator_context[w["env"][valid]], w["aux"][valid, 0])
    errors = wrist_endpoint_errors(w["x1"][valid, 0], w["u"][valid, 0], inputs)
    if len(state) == 0:
        raise RuntimeError("No valid Warp samples for the analytic wrist")
    summary = {
        name: dict(p95=float(torch.quantile(value.flatten(), .95)), maximum=float(value.max()),
                   p95_limit=WRIST_LIMITS[name]) for name, value in errors.items()
    }
    return dict(valid_control_intervals=len(state), requested=batch, split="development",
                switched=sum(int(row["p95"] > row["p95_limit"]) for row in summary.values()) == 0,
                wrist_error=summary)


@torch.no_grad()
def compare_imagined_return(engine, env, *, horizon=None):
    """Independent closed-loop Warp/model comparison at identical qualified RSI poses."""
    horizon = engine.cfg.horizon if horizon is None else horizon
    task = CubeTask(env)
    task.codec = engine.task.codec
    starts = env.starts
    ids = torch.linspace(0, len(starts) - 1, env.num_envs, device=env.device).round().long()
    observation = env.reset(frames=starts[ids])
    model_state, memory, auxiliary = task.read()
    model_alive = model_state.new_ones(len(model_state))
    real_alive = model_alive.bool()
    true_return = torch.zeros_like(model_alive)
    imagined_return = torch.zeros_like(model_alive)
    penetration = torch.zeros_like(model_alive)
    solver_issues = torch.zeros_like(real_alive)
    saturations = torch.zeros_like(model_alive)
    ood = torch.zeros_like(model_alive)
    active_steps = torch.zeros_like(model_alive)
    valid_model = real_alive.clone()
    weights = 0.
    for step in range(horizon):
        discount = engine.cfg.gamma**step
        weights += discount
        actual_action = engine.actor(observation)
        # The world-wide Warp batch stays fixed. A lane contributes only from
        # its chosen start through its first episode boundary.
        actual = env.step(actual_action, auto_reset=True)
        observation = actual.observation
        true_return += discount * torch.where(real_alive, actual.reward.total, 0.)
        saturations += torch.where(real_alive, (actual.action.raw_action.abs() >= .999).float().mean(-1), 0.)
        actual_depth = torch.maximum(actual.contacts.object_penetration, torch.maximum(
            actual.contacts.self_penetration, actual.contacts.cross_penetration))
        penetration = torch.maximum(penetration, torch.where(real_alive, actual_depth, 0.))
        solver_issues |= real_alive & (actual.contacts.overflow | actual.transition.numerical_failure)
        active_steps += real_alive
        real_alive &= ~actual.transition.done

        action = engine.actor(task.policy_observation(model_state, memory, auxiliary))
        command, issued = task.control_target(action, memory, None)
        dynamics = task.dynamics(model_state, task.simulator_context, auxiliary)
        normalized = engine.wm.norm(engine.wm.inputs(dynamics, issued))
        ood += (normalized.abs() > 6).any(-1) & (model_alive > 0)
        successor, contact = engine.wm(model_state, issued, dynamics)
        torque = task.torque(model_state, issued, task.simulator_context)
        reward, outcome, _ = task.reward(successor, memory, action, command, contact.sigmoid(), torque)
        imagined_return += discount * torch.where(model_alive > 0, model_alive * reward, 0.)
        done = task.imagination_done(outcome)
        if engine.cfg.failure_head:
            failure = engine.fail_head(engine.fail_head.features(model_state, issued)).sigmoid()
            done = 1 - (1 - done) * (1 - failure.clamp(max=engine.cfg.failure_clip))
        model_alive *= 1 - done
        memory = task.advance_memory(successor, memory, action, command, outcome, None)
        model_state, auxiliary = task.imagine_push(successor, memory, auxiliary)
        valid_model &= torch.isfinite(successor).all(-1) & torch.isfinite(reward)

    gap = ((imagined_return - true_return) / weights)[valid_model]
    optimism = max(0., float(torch.quantile(gap, .95))) if len(gap) else None
    attempted = float(active_steps.sum())
    return dict(
        horizon=horizon, starts=starts[ids].cpu().tolist(),
        independent_physical_transitions=env.num_envs * horizon,
        independent_physical_solver_substeps=env.num_envs * horizon * SUBSTEPS,
        matched_prefix_physical_transitions=int(attempted),
        finite_model_count=int(valid_model.sum()),
        real_reward_per_discounted_step=float(true_return.mean() / weights),
        imagined_reward_per_discounted_step=float(imagined_return[valid_model].mean() / weights) if len(gap) else None,
        p95_positive_reward_gap=optimism,
        real_termination_rate=float((~real_alive).float().mean()),
        numerical_or_overflow_lanes=int(solver_issues.sum()),
        real_peak_penetration_mm=float(penetration.max() * 1000),
        actual_action_saturation=float(saturations.sum() / max(1., attempted)),
        model_ood_fraction=float(ood.sum() / (len(ood) * horizon)),
    )


def watchdog_allows(report, reference):
    """Use the original S0-5 bounded optimism threshold and matched physical checks."""
    return (report["p95_positive_reward_gap"] is not None
            and report["p95_positive_reward_gap"] <= .10
            and report["finite_model_count"] == len(report["starts"])
            and not report["numerical_or_overflow_lanes"]
            and report["real_termination_rate"] <= reference["real_termination_rate"] + .05
            and report["real_peak_penetration_mm"] <= reference["real_peak_penetration_mm"] + 2.
            and report["model_ood_fraction"] <= reference["model_ood_fraction"] + .10)


@torch.no_grad()
def verify_reward_reuse(engine, checkpoint, asset, reference, starts):
    """Reload the exact WM and score a different reward on fixed physical/WM data."""
    task = engine.task
    original = task.reward_config
    changed = replace(original, position_m=original.position_m * .8)
    sample = engine.buffer.sample(128, 1, split="development")
    w = {k: v[:, 0] for k, v in sample.items() if k in ("x", "x1", "u", "c", "m", "aux", "action")}
    simulator = task.simulator_context[sample["env"]]
    dynamics = task.dynamics(w["x"], simulator, w["aux"])
    old_prediction, old_contact = engine.wm(w["x"], w["u"], dynamics)
    cached = torch.load(Path(checkpoint), map_location=engine.device, weights_only=False)
    engine.wm.load_state_dict(cached["modules"]["wm"])
    task.set_reward_config(changed)
    try:
        new_prediction, new_contact = engine.wm(w["x"], w["u"], dynamics)
        if not torch.equal(old_prediction, new_prediction) or not torch.equal(old_contact, new_contact):
            raise ValueError("A reward-only switch changed physical model outputs")
        actor = engine.actor
        from copy import deepcopy
        policy = deepcopy(actor).cpu().eval()
        before, _ = native_case(asset, reference, starts, policy, original, 0, 50)
        after, _ = native_case(asset, reference, starts, policy, changed, 0, 50)
        fields = ("frame_index", "actual_object_pose", "actual_finger_q", "actual_wrist_pose")
        same = all(np.array_equal(before[name], after[name]) for name in fields)
        if not same or not len(before.get("reward", ())) or len(before["reward"]) != len(after["reward"]):
            raise ValueError("Changing reward altered the fixed-policy physical rollout")
        delta = float(np.abs(before["reward"] - after["reward"]).max())
        if delta <= 0.:
            raise ValueError("Reward configuration did not change the measured reward")
        return dict(status="PASS", fixed_policy_native_intervals=len(before["reward"]),
                    replay_world_model_probes=len(old_prediction),
                    world_model_reload=str(checkpoint), world_model_bitwise_same=True,
                    physical_trajectory_bitwise_same=True, maximum_actual_reward_change=delta,
                    old_object_position_scale_m=original.position_m, new_object_position_scale_m=changed.position_m)
    finally:
        task.set_reward_config(original)
