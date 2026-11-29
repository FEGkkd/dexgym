"""Run one bounded real MuJoCo/SuperMimic optimizer smoke on two screened roots."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
import random
from time import perf_counter

import mujoco
import numpy as np
import torch

from .....algorithms.supermimic.dex_reference.config import SuperMimicConfig
from ..p02.model import RobotModel
from ..v1.learning.adapter import ResidualEnvAdapter
from ..v1.learning.qualification import geometry_errors, scalar_metrics
from ..v1.learning.train import as_numbers, json_file
from ..v1.rmb.build import MODEL_SHA
from ..v1.rmb.schema import TICK_NS
from ..v1.task import DT, HISTORY, JOINTS, SUBSTEPS
from ..v1.task.geometry import difference
from ..v1.task.observation import CausalHistory, CommandMemory, velocity_mask
from ..v1.task.physics import ServoProfile, signature
from ..v1.task.scale_preflight import MODEL_MANIFEST, validate_assets
from ..v1.task.smoke import make_task
from . import CANDIDATE_TASK_ID
from .learning import BoundedLearner, DirectImagination
from .reference import EPISODE_TICKS, make_catalog, select, sha256_file
from .task import DirectResidualTask


COLLECTION_TICKS = 2 * EPISODE_TICKS
HORIZONS = (1, 4, 8)
CHECKPOINT_ROLLOUT_TICKS = 4
SEED = 49


def configuration():
    return SuperMimicConfig(
        seed=SEED, max_iterations=1, buffer_steps=32, warmup_steps=COLLECTION_TICKS, wm_window=8,
        wm_batch=4, wm_batches=1, wm_hidden=(128, 128, 128), wm_only_iters=1, wm_failure_frac=0.,
        pi_batch=2, horizon=8, critic_epochs=1, critic_minibatches=1, failure_head=False,
        action_noise=0., actor_bootstrap_weight=.65, max_step_reward=1.,
        lr=1.1e-4, amp=False, compile=False, compile_policy=False,
    )


def module_snapshot(engine):
    return {name: tuple(p.detach().clone() for p in module.parameters())
            for name, module in engine.modules().items()}


def change_report(engine, snapshot, expected):
    report = {}
    for name, module in engine.modules().items():
        diff = max(float((p.detach() - before).abs().amax())
                   for p, before in zip(module.parameters(), snapshot[name], strict=True))
        if (diff > 0) != (name in expected) or not np.isfinite(diff):
            raise RuntimeError(f"Unexpected parameter update for {name}")
        report[name] = diff
    return report


@torch.no_grad()
def task_controls(task):
    """Measure reward direction and exercise boundaries on the live task ABI."""
    _, feedback, target, observation, _ = task.pending
    geometry = feedback.geometry
    own_velocity = difference(geometry, geometry, DT)
    available = torch.ones_like(target.permitted)
    zero = torch.zeros_like(feedback.q)
    zero_scalar = zero[:, 0]
    memory = CommandMemory(zero, zero, zero, task.physics.servo(), ~available, available)
    empty_history = CausalHistory(task.num_envs, task.builder.frame_dim, task.device)
    actual = task.builder(feedback, target, memory)
    renamed = target._replace(tick_ns=target.tick_ns + 137, generation=target.generation + 19)
    if not torch.equal(actual, task.builder(feedback, renamed, memory)):
        raise RuntimeError("Offline identifiers affected the Actor frame")
    empty_history.append(actual, target.generation, target.tick_ns, available)
    invalid = task.builder(feedback, target._replace(permitted=~available), memory)
    interrupted = empty_history.append(invalid, target.generation, target.tick_ns + TICK_NS, ~available)
    resumed = empty_history.append(actual, target.generation, target.tick_ns + 2 * TICK_NS, available)
    if interrupted.count_nonzero() or resumed[:, :-task.builder.frame_dim].count_nonzero():
        raise RuntimeError("Missing input leaked an invalid or stale Actor history frame")
    if not torch.equal(observation[:, -task.builder.frame_dim:], actual):
        raise RuntimeError("Actor observation differed from its current online builder frame")
    same = target._replace(geometry=geometry, geometry_mask=geometry.geometry_mask, velocity=own_velocity,
                           velocity_mask=velocity_mask(available), pinch_active=geometry.geometry_mask.pinch)
    tips = geometry.tips.clone()
    tips[:, 0, 1, 0] += .010
    detail = geometry.detail._replace(pinch_aperture=geometry.detail.pinch_aperture + .2)
    perturbed = same._replace(geometry=geometry._replace(tips=tips, detail=detail))

    def evaluate(goal, allowed):
        return task.reward(geometry, own_velocity, geometry.geometry_mask, velocity_mask(available), goal,
                           zero, zero, zero, task.guard.scale, available, available, zero_scalar,
                           zero_scalar + task.reward.clearance + task.reward.margin_band, allowed)

    exact, moved, failed = (evaluate(same, available), evaluate(perturbed, available), evaluate(same, ~available))
    if (not (exact.value > moved.value).all() or failed.value.count_nonzero()
            or not (exact.terms["world_tip"] > moved.terms["world_tip"]).all()
            or not (exact.terms["direct_pinch_aperture"] > moved.terms["direct_pinch_aperture"]).all()):
        raise RuntimeError("Direct geometry reward failed same-pose, displacement, pinch or hard-failure controls")
    return {"offline_metadata_invariance": True, "invalid_and_recovered_history_padding": True,
            "same_pose_reward": exact.value.tolist(), "displaced_tip_and_pinch_reward": moved.value.tolist(),
            "hard_failure_reward": failed.value.tolist()}


@torch.no_grad()
def heldout_checks(engine, *, window=None):
    """Replay the held-out lane's actual mean executed command through 1/4/8 steps."""
    adapter = engine.task
    if window is None:
        window = engine.buffer.sample(4, window=HORIZONS[-1], holdout=True)
    if (not (window["env"] == 1).all() or not window["full_step"].all() or not window["physical_valid"].all()
            or not (window["physical_substeps"] == SUBSTEPS).all()
            or not (window["clock_tick"].diff(dim=1) == TICK_NS).all()):
        raise RuntimeError("The sampled scope has no complete contiguous held-out physical check")
    if not torch.allclose(window["u"], window["applied"].mean(2), atol=1e-6, rtol=0.):
        raise RuntimeError("Replay model input differs from the actually applied substep history")
    x0 = x = window["x"][:, 0]
    servo = window["aux"][:, 0]
    sim = adapter.simulator_context[window["env"]]
    states, contacts, computed_applied = [], [], []
    report = {}
    for index in range(HORIZONS[-1]):
        expected_applied = adapter.profile.applied_interval(servo, window["c"][:, index])
        if not torch.allclose(servo, window["aux"][:, index], atol=1e-6, rtol=0.):
            raise RuntimeError("World Model model-side Servo start differs from actual Servo start")
        if not torch.allclose(expected_applied, window["applied"][:, index], atol=1e-6, rtol=0.):
            raise RuntimeError("Actual applied sequence differs from the shared Servo recurrence")
        x, contact = engine.step_wm(x, window["u"][:, index], adapter.dynamics(x, sim, servo))
        if not torch.isfinite(x).all() or not torch.isfinite(contact).all():
            raise FloatingPointError("World Model produced a non-finite held-out state or contact prediction")
        servo = expected_applied[:, -1]
        if not torch.allclose(servo, window["servo_next"][:, index], atol=1e-6, rtol=0.):
            raise RuntimeError("World Model model-side Servo end differs from actual Servo end")
        states.append(x)
        contacts.append(contact)
        computed_applied.append(expected_applied)
        horizon = index + 1
        if horizon in HORIZONS:
            truth = window["x1"][:, index]
            cursor = adapter.decode_memory(window["m"][:, index])["cursor"]
            pinch = adapter.catalog.target(cursor).pinch_active
            q, qd = x0.split(JOINTS, -1)
            cv = torch.cat((q + horizon * DT * qd, qd), -1)
            reports = {}
            for name, predicted in (("world_model", x), ("persistence", x0), ("constant_velocity", cv)):
                errors = geometry_errors(adapter.task.geometry, predicted, truth, pinch)
                errors["active_pinch_max_mm"] = errors["active_pinch_max_mm"][pinch.flatten(1).any(-1)]
                reports[name] = {metric: scalar_metrics(error) for metric, error in errors.items()}
            report[str(horizon)] = reports
    return report, window, {"predicted_state": torch.stack(states, 1), "contact_logits": torch.stack(contacts, 1),
                            "servo_reconstructed_applied": torch.stack(computed_applied, 1)}


def check_reload(original, reloaded, checkpoint, window, predictions):
    reloaded.load(checkpoint)
    for name, module in original.modules().items():
        state = reloaded.modules()[name].state_dict()
        if not all(torch.equal(value, state[key]) for key, value in module.state_dict().items()):
            raise RuntimeError(f"Checkpoint changed {name} network or normalization")
        old_opt = original.optimizers[name].state_dict()
        new_opt = reloaded.optimizers[name].state_dict()
        if old_opt["param_groups"] != new_opt["param_groups"] or old_opt["state"].keys() != new_opt["state"].keys():
            raise RuntimeError(f"Checkpoint changed {name} optimizer layout")
        for key, before in old_opt["state"].items():
            if not all(torch.equal(value.to(new_opt["state"][key][field].device), new_opt["state"][key][field])
                       for field, value in before.items()):
                raise RuntimeError(f"Checkpoint changed {name} optimizer tensors")
    with torch.no_grad():
        obs = window["obs"][:, 0]
        if not torch.equal(original.actor(obs), reloaded.actor(obs)):
            raise RuntimeError("Checkpoint changed Actor inference")
    _, _, check = heldout_checks(reloaded, window=window)
    if not all(torch.equal(before, check[name]) for name, before in predictions.items()):
        raise RuntimeError("Checkpoint changed same-command held-out inference")
    if reloaded.sim_steps != original.sim_steps or reloaded.env.common_step_counter != original.env.common_step_counter:
        raise RuntimeError("Checkpoint changed the elapsed simulation counters")


@torch.no_grad()
def checkpoint_rollout(engine):
    """Exercise the reloaded Actor through independent real physics and safety."""
    obs = engine.obs
    rows = []
    for _ in range(CHECKPOINT_ROLLOUT_TICKS):
        action = engine.actor(obs)
        next_obs, _, terminated, truncated, _ = engine.env.step(action)
        physical = engine.env.last
        rows.append({"valid": physical.valid.tolist(), "physics_substeps": physical.substeps.tolist(),
                     "event": physical.events.tolist(), "reward": physical.reward.tolist(),
                     "max_abs_normalized_action": action.abs().amax(-1).tolist()})
        if (terminated | truncated).any():
            break
        obs = next_obs["policy"]
    return rows


def run(args):
    started = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    gpu = None
    if args.device == "cuda:0":
        free, total = torch.cuda.mem_get_info(args.device)
        gpu = {"name": torch.cuda.get_device_name(args.device), "before_free_bytes": free, "total_bytes": total}
        torch.cuda.reset_peak_memory_stats(args.device)
    if sha256_file(args.model) != MODEL_SHA:
        raise ValueError("Candidate smoke requires the signed 54-axis model")
    robot = RobotModel(args.model)
    profile = ServoProfile()
    physical_identity = signature(robot, profile)
    validate_assets(physical_identity, args.asset_manifest)
    fit, holdout = (select(bank, physical) for bank, physical in zip(args.bank, args.physical, strict=True))
    if any(item.evidence["screen_servo_signature_sha256"] != physical_identity["sha256"] for item in (fit, holdout)):
        raise ValueError("Candidate sidecars were screened under a different signed Servo runtime")
    evidence = {"fit": fit.evidence, "heldout": holdout.evidence, "model_sha256": MODEL_SHA,
                "servo_signature_sha256": physical_identity["sha256"], "device": args.device}
    args.output.mkdir(parents=True, exist_ok=False)
    json_file(args.output / "sealed_inputs.json", evidence)
    factory = partial(DirectResidualTask, calibration=fit.calibration)

    def make_engine(directory):
        task, _, _ = make_task(robot, 2, profile, "B54", args.device, task_type=factory)
        catalog = make_catalog(fit, holdout, task.geometry, args.device)
        env = ResidualEnvAdapter(task, catalog, max_episode=EPISODE_TICKS)
        return BoundedLearner(DirectImagination(env, evidence=evidence), configuration(), directory)

    engine = make_engine(args.output / "engine")
    frame_width = engine.task.frame_dim
    if engine.obs.shape != (2, HISTORY * frame_width) or engine.obs[:, :-frame_width].count_nonzero():
        raise ValueError("Candidate reset did not produce four zero-history frames and the current valid frame")
    if not torch.isfinite(engine.obs).all() or not engine.obs[:, -1].eq(1).all():
        raise ValueError("Candidate reset did not produce a finite current frame")
    controls = task_controls(engine.task.task)
    before = module_snapshot(engine)
    collected = as_numbers(engine.collect(COLLECTION_TICKS))
    replay = engine.buffer.data
    rows = engine.buffer.chronological()
    json_file(args.output / "collection.json", {
        "attempted_intervals": 2 * COLLECTION_TICKS,
        "actual_intervals": engine.sim_steps,
        "legal_intervals_by_lane": replay["physical_valid"][rows].sum(0).tolist(),
        "events_by_tick_and_lane": replay["physical_event"][rows].tolist(),
        "substeps_by_tick_and_lane": replay["physical_substeps"][rows].tolist(),
        "metrics": collected,
    })
    train = replay["full_step"][rows, 0] & replay["valid"][rows, 0]
    delta = replay["x1"][rows, 0][train] - replay["x"][rows, 0][train]
    if not len(delta) or not torch.allclose(engine.wm.delta_norm.mean, delta.mean(0), atol=1e-6, rtol=0.):
        raise RuntimeError("World Model normalization did not use positive forward measured pre-reset deltas")
    wm = as_numbers(engine.fit_world_model())
    wm_diff = change_report(engine, before, {"wm"})
    del before
    after_wm = module_snapshot(engine)
    policy = as_numbers(engine.policy_update())
    policy_diff = change_report(engine, after_wm, {"actor", "critic"})
    del after_wm
    if engine.update_counts != Counter(wm=1, actor=1, critic=1):
        raise RuntimeError("Candidate optimizer counts differ from the bounded authorization")
    horizon_report, heldout_window, predictions = heldout_checks(engine)
    checkpoint = args.output / "smoke_checkpoint.pt"
    engine.save(checkpoint, next_iteration=1)
    reloaded = make_engine(args.output / "reload")
    check_reload(engine, reloaded, checkpoint, heldout_window, predictions)
    actor_rollout = checkpoint_rollout(reloaded)
    columns = ("x", "x1", "aux", "servo_next", "u", "c", "action", "requested", "applied", "ctrl_sequence",
               "torque_sequence", "physical_substeps", "physical_event", "contact", "contact_depth", "clock_tick")
    trace = args.output / "heldout_1_4_8_trace.npz"
    with trace.open("xb") as stream:
        np.savez_compressed(stream, **{key: heldout_window[key].cpu().numpy() for key in columns},
                            **{key: value.cpu().numpy() for key, value in predictions.items()})
    if gpu is not None:
        torch.cuda.synchronize(args.device)
        gpu.update(after_free_bytes=torch.cuda.mem_get_info(args.device)[0],
                   peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(args.device),
                   peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(args.device))
    actor_substeps = [count for row in actor_rollout for count in row["physics_substeps"]]
    total_intervals = engine.sim_steps + sum(count > 0 for count in actor_substeps)
    report = {"scope": "CANDIDATE_REAL_PHYSICS_BOUNDED_OPTIMIZER_SMOKE", "task_id": CANDIDATE_TASK_ID,
              "formal_training_qualified": False, "formal_rmb_coverage_credit": False,
              "hardware_authority": False, "inputs": evidence, "mujoco_version": mujoco.__version__,
              "torch_version": torch.__version__, "backend": type(engine.task.reader).__name__,
              "gpu_allocation": gpu,
              "actor_input_shape": list(engine.obs.shape), "causal_history_frames": HISTORY,
              "actions": JOINTS, "arm_residual_degrees": 8, "hand_residual_degrees": 5,
              "model_state": "q[54] + qd[54]", "model_auxiliary_state": "Servo[54]",
              "model_delta": "pre-reset end minus measured start on complete fit transitions",
              "model_control": "mean of actually applied Servo targets; issued and all substeps retained",
              "interval_ns": TICK_NS, "physical_substeps_per_tick": SUBSTEPS,
              "max_attempted_physical_intervals": 2 * (COLLECTION_TICKS + CHECKPOINT_ROLLOUT_TICKS),
              "actual_physical_intervals": total_intervals, "collection_physical_intervals": engine.sim_steps,
              "actual_substeps": int(replay["physical_substeps"][rows].sum()) + sum(actor_substeps),
              "fully_legal_intervals_by_lane": replay["physical_valid"][rows].sum(0).tolist(),
              "imagination_consecutive_tick_ns": TICK_NS, "imagined_transitions": engine.imagined_transitions,
              "task_controls": controls,
              "optimizer_updates": dict(engine.update_counts), "gradient_norms": engine.last_gradients,
              "optimizer_parameter_max_changes": {"world_model_stage": wm_diff, "policy_stage": policy_diff},
              "collection_metrics": collected, "wm_fit_metrics": wm, "policy_metrics": policy,
              "heldout_same_executed_control": horizon_report,
              "heldout_window_draws": int(heldout_window["env"].numel()),
              "heldout_distinct_start_ticks": heldout_window["clock_tick"][:, 0].unique().tolist(),
              "reloaded_actor_physical_rollout": actor_rollout,
              "heldout_trace_sha256": sha256_file(trace), "checkpoint_sha256": sha256_file(checkpoint),
              "checkpoint_reload": "verified_network_optimizer_normalization_and_inference",
              "resume_scope": "refill_required", "elapsed_seconds": perf_counter() - started}
    json_file(args.output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--asset-manifest", type=Path, default=MODEL_MANIFEST)
    parser.add_argument("--bank", type=Path, action="append", required=True, help="Fit then held-out candidate manifest")
    parser.add_argument("--physical", type=Path, action="append", required=True, help="Matching physical manifests")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    if len(args.bank) != 2 or len(args.physical) != 2:
        parser.error("Supply exactly two independent candidate and physical manifest pairs")
    result = run(args)
    print(result["scope"], result["backend"], result["optimizer_updates"], result["checkpoint_sha256"], flush=True)


if __name__ == "__main__":
    main()
