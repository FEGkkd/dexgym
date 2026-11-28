"""Run CPU-only V1-B/C0 physical interface checks on isolated fictional inputs."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import mujoco
import numpy as np
import torch

from ......algorithms.supermimic.dex_reference.config import SuperMimicConfig
from ...p02.model import RobotModel
from ..rmb.build import MODEL_SHA
from ..rmb.schema import TICK_NS, file_sha, write_json
from ..task import DT, HISTORY, JOINTS, PHYSICS_DT, SUBSTEPS
from ..task.geometry import GeometryVelocity, error6
from ..task.intent_candidate import IndependentGoalGeometry, IndependentGoalMask, IntentResidualTask, RelativeIntent
from ..task.observation import geometry_mask, velocity_mask
from ..task.physics import ServoProfile, signature
from ..task.safety import Stop
from ..task.scale_preflight import MODEL_MANIFEST, validate_assets
from ..task.smoke import make_task, smoke, target_frame
from .adapter import ImaginationAdapter, ResidualEnvAdapter
from .catalog import FrameCatalog
from .qualification import HORIZON, compare, summarize
from .synthetic_preflight import COLLECTION_STEPS, smoke_catalog
from .train import PreActorLearner


CASE_NAMES = ("static_hold", "dynamic_tracking", "hand_motion", "dual_arm_coordination",
              "residual_response", "held_out_composition")
EPISODE_TICKS = 16
PROBE_TASK_ID = "wholebody-s05-pretraining-intent-candidate"


class CandidateAdapter(ImaginationAdapter):
    task_id = PROBE_TASK_ID
    freeze_actor_norm = True


class InterfaceEngine(PreActorLearner):
    def optimize(self, name, loss):
        raise RuntimeError(f"The interface candidate cannot update {name}")


def synthetic_cases(task, home):
    """Build separately specified position commands and fictional task-space intent."""
    cases, frames = len(CASE_NAMES), EPISODE_TICKS
    phase = torch.arange(frames, dtype=home.dtype) * .28
    nominal = home[:1, None].expand(cases, frames, JOINTS).clone()
    nominal[1, :, 0] += .012 * phase.sin()
    nominal[2][:, [17, 37]] += .018 * phase.sin()[:, None]
    nominal[3][:, [0, 7]] += .012 * phase.sin()[:, None] * torch.tensor([1., -1.])
    nominal[5][:, [1, 8, 18, 39]] += .010 * (phase * 1.5).sin()[:, None]
    nominal_rate = torch.cat((torch.zeros_like(nominal[:, :1]), nominal.diff(dim=1) / DT), dim=1)
    flat = nominal.flatten(0, 1)
    reference = target_frame(task, flat, 0)
    # Target values use fixed fictional task-space offsets from a known frame.
    # Changing the command waveform above leaves these target values unchanged.
    base = task.geometry(home[:1].expand(len(flat), -1))
    wave = phase.sin().repeat(cases)
    motion = torch.arange(cases).repeat_interleave(frames).ne(0) * wave
    shift = flat.new_tensor((.002, -.001, .003)) + motion[:, None] * flat.new_tensor((.001, .002, 0.))
    wrist = base.wrist + shift[:, None]
    tips = base.tips + shift[:, None, None]
    local = base.local.clone()
    local[:, :, 1, -1, 2] += .002 + .001 * motion[:, None]
    pinch = base.pinch.clone()
    pinch[:, :, 0, 2] += .003 + .001 * motion[:, None]
    cross = base.cross + flat.new_tensor((0., .002, .001))
    p, r = base.relative
    relative = RelativeIntent(p + flat.new_tensor((0., -.001, .001)), r)
    goal = IndependentGoalGeometry(wrist, base.rotation, local, tips, pinch, cross, relative)

    def rate(points):
        view = points.unflatten(0, (cases, frames))
        return torch.cat((torch.zeros_like(view[:, :1]), view.diff(dim=1) / DT), dim=1).flatten(0, 1)

    identities = torch.arange(cases).repeat_interleave(frames)
    mask = reference.geometry_mask
    tip_eligible = mask.tips & identities[:, None, None].ne(2)
    wrist_orientation = mask.wrist.clone()
    wrist_orientation[identities == 5, 1] = False
    targets = reference._replace(
        nominal_velocity=nominal_rate.flatten(0, 1), geometry=goal,
        velocity=GeometryVelocity(rate(wrist), reference.velocity.wrist_angular, rate(tips)),
        geometry_mask=IndependentGoalMask(mask.wrist, wrist_orientation, tip_eligible, mask.local,
                                          mask.pinch, mask.cross, mask.relative, mask.relative),
        velocity_mask=reference.velocity_mask._replace(tips=tip_eligible), generation=identities,
        tick_ns=torch.arange(frames).repeat(cases) * TICK_NS,
    )
    remaining = torch.arange(frames, 0, -1).repeat(cases)
    return FrameCatalog(targets, identities, identities, remaining, tuple(range(cases - 1)), (cases - 1,))


def check_reward_and_gradient(task, actor, observation, target):
    """Exercise the normalized actor, projection, goal masks and Torch geometry."""
    zeros = torch.zeros_like(target.nominal)
    allowed = torch.ones(len(zeros), dtype=torch.bool)
    floor = torch.full((len(zeros),), task.reward.clearance + task.reward.margin_band)

    def score(geometry, reference, *, legal=allowed, residual=zeros, clearance=floor):
        return task.reward(geometry, target.velocity, geometry_mask(allowed), velocity_mask(allowed),
                           reference, residual, zeros, zeros, task.guard.scale, allowed, allowed,
                           torch.zeros_like(floor), clearance, legal, soft=True)

    actual = task.geometry(target.nominal)
    original = score(actual, target)
    changed_nominal = target._replace(nominal=target.nominal + 42.)
    torch.testing.assert_close(score(actual, changed_nominal).value, original.value, rtol=0, atol=0)
    aligned = score(target.geometry, target)
    if not (aligned.value > original.value).all():
        raise AssertionError("Reward did not prefer alignment with independent geometry")
    bad_tips = target.geometry._replace(tips=torch.full_like(target.geometry.tips, float("nan")))
    no_tip = target.geometry_mask._replace(tips=torch.zeros_like(target.geometry_mask.tips))
    masked = target._replace(geometry_mask=no_tip)
    torch.testing.assert_close(score(actual, masked._replace(geometry=bad_tips)).value, score(actual, masked).value,
                               rtol=0, atol=0)
    orientation_mask = target.geometry_mask._replace(wrist_orientation=torch.zeros_like(allowed[:, None].expand(-1, 2)))
    pose_masked = score(actual, target._replace(geometry_mask=orientation_mask))
    if pose_masked.terms["wrist_orientation_count"].any() or not (pose_masked.terms["wrist_position_count"] == 2).all():
        raise AssertionError("Position eligibility depended on the orientation mask")
    if score(actual, target, legal=~allowed).value.any():
        raise AssertionError("Illegal execution received reward")
    stressed = score(actual, target, residual=.5 * task.guard.scale.expand_as(zeros),
                     clearance=torch.full_like(floor, task.reward.clearance))
    if not (stressed.value < original.value).all():
        raise AssertionError("Stability and legal clearance did not change reward")

    with torch.enable_grad():
        actor_input = observation.detach().clone().requires_grad_(True)
        action = actor(actor_input)
        candidate = target.nominal + action * task.guard.scale
        projected = task.guard.project(candidate, target.nominal)
        soft = score(task.geometry(projected), target, residual=projected - target.nominal)
        input_grad, action_grad = torch.autograd.grad(soft.value.sum(), (actor_input, action))
        if (action.shape != (len(zeros), JOINTS) or not (action.abs() <= 1).all()
                or not all(torch.isfinite(value).all() and value.count_nonzero() for value in (input_grad, action_grad))):
            raise AssertionError("Actor/projection/geometry did not produce a finite nonzero gradient")
    return {"nominal_mutation_invariance": True, "independent_target_preference": True,
            "world_tip_mask": True, "separate_position_orientation_masks": True, "illegal_reward_zero": True,
            "residual_stability_and_clearance": True, "finite_nonzero_actor_and_action_gradients": True,
            "nonzero_action_gradient_channels": int(action_grad.ne(0).any(0).sum())}


def zero_residual_episodes(robot, profile):
    baseline, home, reset_baseline = make_task(robot, 2, profile, "B0", "cpu", task_type=IntentResidualTask)
    actor_task, _, reset_actor = make_task(robot, 2, profile, "B54", "cpu", task_type=IntentResidualTask)
    catalog = synthetic_cases(baseline, home)
    starts = torch.tensor([1, 3]) * EPISODE_TICKS
    initial = None
    actual = {"b0": [], "b54_zero": []}
    for tick in range(EPISODE_TICKS):
        goal = catalog.target(starts + tick)
        obs = baseline.observe(goal)
        torch.testing.assert_close(obs, actor_task.observe(goal), rtol=0, atol=0)
        if not torch.isfinite(obs).all():
            raise AssertionError("Nonfinite B0/B54 observation")
        if tick == 0:
            initial = obs.clone()
        end = torch.full((2,), tick == EPISODE_TICKS - 1, dtype=torch.bool)
        b0 = baseline.step(torch.full_like(home, .75), truncated=end)
        b54 = actor_task.step(torch.zeros_like(home), truncated=end)
        actual["b0"].append(b0)
        actual["b54_zero"].append(b54)
        for field in ("requested", "c", "applied", "ctrl", "x1_pre_reset", "events", "reward"):
            torch.testing.assert_close(getattr(b0, field), getattr(b54, field), rtol=0, atol=0)
        if not (b0.valid & b0.full_step & (b0.substeps == SUBSTEPS) & ~b0.terminated).all():
            raise AssertionError(f"The B0 fixture failed at tick {tick}, events {b0.events.tolist()}")
    assert b0.truncated.all() and b54.truncated.all()
    final = b0.x1_pre_reset.clone()
    reset_baseline()
    reset_actor()
    torch.testing.assert_close(final, b0.x1_pre_reset, rtol=0, atol=0)
    # Reuse generation/tick values that would otherwise admit the prior trajectory.
    reused = catalog.target(starts)._replace(tick_ns=torch.full((2,), EPISODE_TICKS * TICK_NS))
    restarted = actor_task.observe(reused)
    torch.testing.assert_close(initial, restarted, rtol=0, atol=0)
    invalid = torch.zeros_like(home)
    invalid[0, 0] = torch.nan
    fallback = actor_task.step(invalid)
    if not bool(fallback.fallback[0] and fallback.events[0] & Stop.INVALID_ACTION
                and not fallback.valid[0] and fallback.valid[1] and fallback.reward[0] == 0):
        raise AssertionError("One invalid lane contaminated the other lane or scored its hold")
    actor_task.observe(catalog.target(starts + 1)._replace(tick_ns=reused.tick_ns + TICK_NS))
    extreme = torch.ones_like(home)
    projected = actor_task.step(extreme)
    if (not actor_task.guard.positions_valid(projected.c).all()
            or not (projected.c - fallback.c).abs().le(actor_task.guard.max_step + 1e-6).all()
            or torch.equal(projected.requested, projected.c)):
        raise AssertionError("Full-width extreme residual escaped projection or hold")
    fields = ("x", "x1_pre_reset", "action", "requested", "c", "applied", "ctrl", "events", "reward", "substeps",
              "valid", "terminated", "truncated")
    traces = {f"{mode}_{field}": torch.stack([getattr(row, field) for row in rows])
              for mode, rows in actual.items() for field in fields}
    report = {"episodes_per_mode": 2, "episode_ticks": EPISODE_TICKS,
              "matched_dynamic_transitions": 2 * EPISODE_TICKS, "b0_b54_exact_parity": True,
              "actor_observation_shape": list(initial.shape), "reset_history_and_pre_reset_feedback": True,
              "nan_lane_fallback_and_batch_isolation": True, "extreme_residual_projection": True,
              "physical_transitions": 4 * EPISODE_TICKS + int(fallback.substeps.gt(0).sum())
              + int(projected.substeps.gt(0).sum())}
    return report, traces


def check_replay(engine, adapter):
    """Prove real-state targets, source segregation, and removal of future rows."""
    engine.collect(COLLECTION_STEPS)
    replay = engine.buffer
    rows = replay.chronological()
    data = replay.data
    if engine.sim_steps != 2 * COLLECTION_STEPS or not data["full_step"][rows].all():
        raise AssertionError("The synthetic RMB did not yield the expected actual transition count")
    if data["source_train"][rows, 1].any() or not data["source_train"][rows, 0].all():
        raise AssertionError("Replay source roles crossed a lane boundary")
    if data["source_id"][rows, 0].unique().item() == data["source_id"][rows, 1].unique().item():
        raise AssertionError("The held-out source identity matched the fit source")
    if engine.wm.norm.count.item() != COLLECTION_STEPS or engine.wm.delta_norm.count.item() != COLLECTION_STEPS:
        raise AssertionError("Held-out transitions reached dynamics preprocessing or fit data were counted twice")
    if engine.actor.norm.count.item():
        raise AssertionError("The candidate actor normalizer was updated")
    if not torch.allclose(adapter.env.last.u, adapter.env.last.applied.mean(1), rtol=0, atol=2e-7):
        raise AssertionError("Replay input did not match applied physical control")
    prefix_times, lanes = torch.tensor([0, 2, 4]), torch.zeros(3, dtype=torch.long)
    before = replay._history(prefix_times, lanes)
    future = data["obs"][rows[5:], 0].clone()
    try:
        for future_observations in (torch.zeros_like(future), torch.full_like(future, 32.)):
            data["obs"][rows[5:], 0] = future_observations
            torch.testing.assert_close(before, replay._history(prefix_times, lanes), rtol=0, atol=0)
    finally:
        data["obs"][rows[5:], 0] = future
    for holdout in (False, True):
        window = replay.sample(4, window=HORIZON, holdout=holdout)
        if ((window["env"] != int(holdout)).any() or not window["valid"].all()
                or not (window["clock_tick"].diff(dim=1) == TICK_NS).all()):
            raise AssertionError("Replay used a different role, a gap or an invalid observation")
        x = window["x"][:, 0]
        auxiliary = window["aux"][:, 0]
        features = adapter.dynamics(x, adapter.simulator_context[window["env"]], auxiliary)
        state, logits = engine.step_wm(x, window["u"][:, 0], features)
        if (state.shape != x.shape or logits.shape != (len(x), adapter.contact_dim)
                or not torch.isfinite(state).all() or not torch.isfinite(logits).all()):
            raise AssertionError("Dynamics inference could not consume a split-safe real transition")
    return {"physical_transitions": engine.sim_steps, "fit_normalizer_rows": int(engine.wm.norm.count),
            "synthetic_root_roles_disjoint": True, "future_frame_mutation_invariance": True,
            "causal_window_horizon": HORIZON, "allocated_replay_bytes": replay.allocated_bytes}


def world_model_cases(robot, profile, wm):
    task, home, _ = make_task(robot, len(CASE_NAMES), profile, "B54", "cpu", task_type=IntentResidualTask)
    catalog = synthetic_cases(task, home)
    starts = torch.arange(len(CASE_NAMES)) * EPISODE_TICKS
    x0 = task.physics.state()
    s0 = task.physics.servo()
    rows = {}
    for tick in range(HORIZON):
        goal = catalog.target(starts + tick)
        action = torch.zeros_like(home)
        action[4, [0, 7, 17, 37]] = .04
        action[5, [0, 7, 17, 37]] = -.03
        task.observe(goal)
        tr = task.step(action)
        measured = task.geometry(tr.x1_pre_reset[:, :JOINTS])
        wrist_error = error6(measured.wrist, measured.rotation, goal.geometry.wrist, goal.geometry.rotation)
        wrist_error = torch.where(torch.cat((goal.geometry_mask.wrist_position[..., None].expand(-1, -1, 3),
                                             goal.geometry_mask.wrist_orientation[..., None].expand(-1, -1, 3)), -1),
                                  wrist_error, 0.)
        tip_error = torch.where(goal.geometry_mask.tips[..., None], measured.tips - goal.geometry.tips, 0.)
        values = dict(state_before=tr.x, state=tr.x1_pre_reset, requested=tr.requested, issued=tr.c,
                      applied=tr.applied, effective=tr.u, control=tr.ctrl, action=tr.action, full=tr.full_step,
                      eligible=tr.valid, physical=tr.substeps > 0, substeps=tr.substeps, contact=tr.contact,
                      depth=tr.contact_depth_m, pinch=goal.pinch_active, nominal=goal.nominal, event=tr.events,
                      fallback=tr.fallback, reward=tr.reward, wrist_error=wrist_error, tip_error_m=tip_error,
                      world_tip_eligible=goal.geometry_mask.tips, wrist_orientation_eligible=goal.geometry_mask.wrist_orientation,
                      clock_tick=goal.tick_ns, source_id=goal.generation,
                      synthetic_source_holdout=goal.generation.eq(len(CASE_NAMES) - 1))
        for key, value in values.items():
            rows.setdefault(key, []).append(value.clone())
    trace = {key: torch.stack(value) for key, value in rows.items()}
    if not trace["eligible"].all() or not trace["full"].all():
        raise AssertionError(f"One synthetic scenario violated physical execution: {trace['event'].tolist()}")
    nominal_gap = (trace["state"][..., :JOINTS] - trace["nominal"]).abs().amax((0, 2))
    x_gap = (trace["state"][..., :JOINTS] - trace["state"][:, :1, :JOINTS]).abs().amax((0, 2))
    if not (nominal_gap[1:] > 1e-5).all() or not (x_gap[1:] > 1e-5).all():
        raise AssertionError("A moving case did not yield evidence distinct from nominal or static execution")

    # Check all ten recorded substeps separately before checking the FP32
    # replay approximation. This distinguishes indexing errors from roundoff.
    servo = s0.double()
    reference_applied = []
    for issued in trace["issued"]:
        interval = profile.applied_interval(servo, issued.double())
        reference_applied.append(interval.to(s0.dtype))
        servo = interval[:, -1]
    applied_difference = (torch.stack(reference_applied) - trace["applied"]).abs().amax((0, 2, 3))
    applied_roundoff = torch.finfo(s0.dtype).eps * trace["applied"].abs().amax().clamp_min(1.)
    if (applied_difference > applied_roundoff).any():
        raise AssertionError(f"Recorded substeps differ from the FP64 servo recurrence: {applied_difference.tolist()}")

    predictions = compare(task, wm, x0, s0, trace)
    for name, prediction in predictions.items():
        if not torch.isfinite(prediction).all():
            raise AssertionError(f"Nonfinite prediction output {name}")
    # Native MuJoCo stores its servo in double precision before exporting to
    # float32. Replay recomputes ten samples and recursively feeds float32.
    servo_roundoff = 8 * torch.finfo(s0.dtype).eps * trace["effective"].abs().amax().clamp_min(1.)
    servo_difference = predictions["servo_mae"].max()
    if servo_difference > servo_roundoff:
        raise AssertionError(f"Servo recurrence error {float(servo_difference):.9g} rad exceeds "
                             f"float32 allowance {float(servo_roundoff):.9g} rad")
    arrays = {**trace, **predictions}
    cases = {}
    for index, name in enumerate(CASE_NAMES):
        single = {key: value[:, index:index + 1] for key, value in arrays.items()}
        comparisons = summarize(task.geometry, single)
        for row in comparisons.values():
            for item in row["comparisons"]["wm"].values():
                if item is not None:
                    for field in ("numeric_threshold_met", "threshold"):
                        item.pop(field)
        cases[name] = {"source_role": ("synthetic_external_holdout" if index == len(CASE_NAMES) - 1
                                      else "synthetic_interface_case"),
                       "physical_transitions": HORIZON, "max_measured_nominal_gap_rad": float(nominal_gap[index]),
                       "max_measured_difference_from_static_rad": float(x_gap[index]),
                       "servo_substep_max_error_rad_against_fp64": float(applied_difference[index]),
                       "servo_replay_float32_allowance_rad": float(servo_roundoff), "horizons": comparisons}
    return cases, arrays


def resources(replay, adapter):
    replay_bytes_per_transition = replay.allocated_bytes // (replay.capacity * replay.num_envs)
    layers = (adapter.dynamics_dim + JOINTS, 1280, 1280, 1280, adapter.state_dim + adapter.contact_dim)
    parameters = sum((a + 1) * b for a, b in zip(layers[:-1], layers[1:], strict=True))
    parameters += 2 * sum(layers[1:-1])  # LayerNorm scale and bias.
    cpu_peak_bytes = None
    if sys.platform == "linux":
        from resource import RUSAGE_SELF, getrusage

        cpu_peak_bytes = getrusage(RUSAGE_SELF).ru_maxrss * 1024
    return {"measured_linux_peak_rss_bytes": cpu_peak_bytes, "gpu_run": False,
            "estimated_1800_by_1024_replay_bytes_at_candidate_schema": replay_bytes_per_transition * 1024 * 1800,
            "estimated_wm_1280x3_fp32_parameter_gradient_adam_bytes": 4 * 4 * parameters,
            "gpu_estimate_excludes": ["activations", "allocator overhead", "MuJoCo Warp", "other networks"]}


@torch.no_grad()
def run(model, directory, asset_manifest=MODEL_MANIFEST):
    start = perf_counter()
    if file_sha(model) != MODEL_SHA:
        raise ValueError("Candidate must use the signed S0-5 54 DoF model")
    torch.manual_seed(49)
    robot = RobotModel(model)
    profile = ServoProfile()
    validate_assets(signature(robot, profile), asset_manifest)
    axis_probes = smoke(robot, environments=1, steps=1, device="cpu")
    if not axis_probes["pass"]:
        raise AssertionError("Signed model did not pass the 54 physical actuator probes")
    baseline, b0_arrays = zero_residual_episodes(robot, profile)
    task, home, _ = make_task(robot, 2, profile, "B54", "cpu", task_type=IntentResidualTask)
    with TemporaryDirectory(prefix="s05-readiness-interface-") as temporary:
        scratch = Path(temporary)
        catalog, manifest = smoke_catalog(scratch, robot, "cpu")
        env = ResidualEnvAdapter(task, catalog, max_episode=12)
        adapter = CandidateAdapter(env, smoke=True)
        cfg = SuperMimicConfig(seed=49, max_iterations=1, buffer_steps=32, warmup_steps=COLLECTION_STEPS,
                               horizon=HORIZON, wm_hidden=(128, 128, 128), amp=False, optimizer="adam",
                               compile=False, compile_policy=False, profile_training=False, action_noise=0.)
        engine = InterfaceEngine(adapter, cfg, scratch / "engine")
        reward = check_reward_and_gradient(task, engine.actor, engine.obs, synthetic_cases(task, home).target(
            torch.tensor([0, EPISODE_TICKS])))
        replay = check_replay(engine, adapter)
        case_report, arrays = world_model_cases(robot, profile, engine.wm)
        checkpoint = scratch / "candidate-interface.pt"
        engine.save(checkpoint)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (payload["format_version"] != 1 or payload["task_id"] != PROBE_TASK_ID or engine.update_counts
                or any(optimizer.state for optimizer in engine.optimizers.values())
                or any(value["state"] for value in payload["optimizers"].values())):
            raise AssertionError("Unexpected checkpoint format or candidate parameter update")
        checkpoint_bytes = checkpoint.stat().st_size
        parameter_count = sum(parameter.numel() for parameter in engine.wm.parameters())
        resource_estimate = resources(engine.buffer, adapter)
        replay["temporary_checkpoint_format_version"] = payload["format_version"]
        replay["temporary_checkpoint_bytes"] = checkpoint_bytes
    trace_path = directory / "synthetic_physical_wm_trace.npz"
    with trace_path.open("xb") as stream:
        np.savez_compressed(stream, **{key: value.numpy() for key, value in {**arrays, **b0_arrays}.items()})
    physical_count = (axis_probes["real_transitions"] + baseline["physical_transitions"]
                      + replay["physical_transitions"] + len(CASE_NAMES) * HORIZON)
    return {"scope": "DIAGNOSTIC_ONLY_PRETRAINING_INTERFACE_SYNTHETIC", "model_sha256": MODEL_SHA,
            "physical_profile_sha256": axis_probes["model"]["sha256"], "device": "cpu",
            "signed_asset_manifest_sha256": file_sha(asset_manifest),
            "mujoco_version": mujoco.__version__, "torch_version": torch.__version__,
            "canonical_joint_count": JOINTS, "policy_hz": round(1 / DT), "physics_hz": round(1 / PHYSICS_DT),
            "substeps_per_policy_tick": SUBSTEPS, "causal_history_frames": HISTORY,
            "residual_limits_degrees": {"arm": 8, "hand": 5}, "v1_b_zero_residual": baseline,
            "v1_b_signed_all_axis_physical_probes": axis_probes, "candidate_reward": reward,
            "v1_c0_replay": replay, "v1_c0_untrained_prediction_cases": case_report,
            "synthetic_disk_manifest_sha256": manifest, "production_bank_admission_denied": True,
            "trace_sha256": file_sha(trace_path), "world_model_parameters": parameter_count,
            "candidate_config": cfg.to_dict(), "resources": resource_estimate,
            "checkpoint_task_id": PROBE_TASK_ID, "optimizer_updates": 0, "training_qualified": False,
            "physical_transitions": physical_count, "cpu_elapsed_seconds": perf_counter() - start,
            "qualification": {"G-B": "NOT_QUALIFIED", "G-C0": "NOT_QUALIFIED"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--asset-manifest", type=Path, default=MODEL_MANIFEST)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = run(args.model, args.out.parent, args.asset_manifest)
    write_json(args.out, report)
    print(f"{report['scope']} sha256={file_sha(args.out)}")


if __name__ == "__main__":
    main()
