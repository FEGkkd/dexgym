"""Qualify and time the V1-D single-reference Cube1 task without a long training run."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .assets import load_object_asset
from .baseline_3000 import GRAVITY_RAMP, SolverCapacity, gpu_log
from .contact_reduce import WarpContactReduction
from .env import EnvConfig, TrackingEnv
from .mdp import RewardConfig
from .physics.native import NativePhysics
from .physics.warp import WarpPhysics
from .ppo_evaluate import physical_case
from .ppo_train import PPOConfig, load_checkpoint_models, train
from .reference.cube1 import CLIP_ID, load_cube1_reference
from .reference.rsi import qualify_rsi


HORIZON = 50
ROLLOUT = 64
SEED = 49
SMALL_WORLDS = 128
SMALL_UPDATES = 12
SMALL_RECOVERY_TOTALS = (100, 200)
CONTACTS_PER_WORLD = 128
CONSTRAINTS_PER_WORLD = 512
BENCHMARK_GRAVITY = .5


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def qualify(asset, reference, output):
    horizons = (HORIZON, 150, 400, reference.control_intervals)
    reports = {}
    masks = []
    for name, backend in (("native", NativePhysics), ("warp", WarpPhysics)):
        physics = backend(asset.load_model())
        result = qualify_rsi(reference, physics)
        reports[name] = result.report(reference, horizons=horizons)
        masks.append(result.mask.copy())
        print(f"{name} RSI: {result.mask.sum()}/{reference.num_states}", flush=True)
    write(output / "rsi_qualification.json", reports)
    starts = np.flatnonzero(masks[0] & masks[1])
    if any(row["status"] != "PASS" for row in reports.values()) or (starts + HORIZON < reference.num_states).sum() < 3:
        raise RuntimeError("Cube1 lacks shared qualified native/Warp starts")
    return starts


def make_env(model, reference, starts, worlds, gravity, device="cuda:0", *,
             fused_contacts=True, reward_config=RewardConfig()):
    config = EnvConfig(num_envs=worlds, device=device, horizon=HORIZON, gravity=gravity, seed=SEED,
                       contacts_per_world=CONTACTS_PER_WORLD, constraints_per_world=CONSTRAINTS_PER_WORLD,
                       reward=reward_config)
    env = TrackingEnv(config, model=model, reference=reference, qualified_frames=starts)
    if fused_contacts and env.device.type == "cuda":
        with env.batch.stream():
            env.batch._contacts = WarpContactReduction(env.batch)
    return env


def training_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def diagnostics(env, output, worlds, updates, *, exercise_gravity, resume=None, prior_updates=0):
    monitor = SolverCapacity(env)
    gravity_levels = tuple(GRAVITY_RAMP.values())
    milestones = range(1, len(gravity_levels)) if exercise_gravity else ()
    def advance_gravity(update, _checkpoint, horizon, _gravity):
        return horizon, gravity_levels[update]

    config = PPOConfig(rollout=ROLLOUT, checkpoint_every=500, gravity_conditioning=True)
    run_start = perf_counter()
    with gpu_log(output.parent / f"{output.name}_gpu.csv"):
        result = train(env, output, updates, config, milestones=milestones,
                       evaluate_checkpoint=advance_gravity if exercise_gravity else None,
                       solver_capacity=monitor, resume=resume)
    rows = training_rows(output / "training_metrics.jsonl")
    seconds = perf_counter() - run_start
    if (len(rows) != updates or result["transitions"] != worlds * ROLLOUT * (updates + prior_updates)
            or any(row["numerical_failure"] or row["overflow"] or row["solver_overflow_world_substeps"] for row in rows)
            or result["actor_max_delta"] <= 0 or result["critic_max_delta"] <= 0):
        raise RuntimeError("PPO diagnostic failed its sample or numerical checks")
    if exercise_gravity and tuple(row["gravity"] for row in rows[:5]) != gravity_levels:
        raise RuntimeError("Small pilot did not exercise all gravity levels")
    peak_constraints = max(row["solver_peak_world_constraints"] for row in rows)
    peak_contacts = max(row["solver_peak_global_contacts"] for row in rows)
    if peak_constraints >= CONSTRAINTS_PER_WORLD or peak_contacts >= worlds * CONTACTS_PER_WORLD:
        raise RuntimeError("PPO diagnostic exhausted a solver buffer")
    return dict(status="PASS", worlds=worlds, updates=updates + prior_updates, updates_this_stage=updates, rollout=ROLLOUT,
                gravity=[row["gravity"] for row in rows], transition_count=result["transitions"],
                actor_max_delta=result["actor_max_delta"], critic_max_delta=result["critic_max_delta"],
                peak_world_constraints=peak_constraints, peak_global_contacts=peak_contacts,
                overflow_world_substeps=0, numerical_failures=0,
                measured_run_seconds=seconds, latest_row=rows[-1])


def replay_pilot(asset, reference, starts, checkpoint, output, *, reward_config=RewardConfig()):
    actor, _, payload = load_checkpoint_models(checkpoint, "cpu")
    if payload["reference_sha256"] != reference.sha256:
        raise ValueError("The pilot checkpoint belongs to a different clip")
    env = make_env(asset.load_model(), reference, starts, 1, 1., device="cpu", reward_config=reward_config)
    eligible = starts[starts + HORIZON < reference.num_states]
    fixed = eligible[np.linspace(0, len(eligible) - 1, 6, dtype=int)]
    results = []
    for start in fixed:
        cases = {}
        for name, policy in (("zero", None), ("ppo", actor)):
            trace, result, _ = physical_case(env, int(start), HORIZON, policy)
            np.savez_compressed(output / f"native_{start:04d}_{name}.npz", **trace)
            cases[name] = {k: result[k] for k in (
                "observed_control_intervals", "complete", "tracking_gate_pass", "numerical_failure",
                "clock_discontinuities", "mid_episode_resets", "unexpected_drops", "failure", "observed_time_metrics",
            )}
        results.append(dict(start=int(start), **cases))
    valid = all(not row[key]["numerical_failure"] and not row[key]["clock_discontinuities"]
                and not row[key]["mid_episode_resets"] for row in results for key in ("zero", "ppo"))
    completed = sum(row["ppo"]["complete"] for row in results)
    full_env = TrackingEnv(EnvConfig(num_envs=1, device="cpu", horizon=reference.control_intervals,
                                    reward=reward_config),
                           model=asset.load_model(), reference=reference, qualified_frames=starts)
    full = {}
    for name, policy in (("zero", None), ("ppo", actor)):
        trace, result, _ = physical_case(full_env, 0, reference.control_intervals, policy)
        np.savez_compressed(output / f"native_full_{name}.npz", **trace)
        full[name] = result
    valid &= all(not result["numerical_failure"] and not result["mid_episode_resets"] for result in full.values())
    report = dict(status="PASS" if valid and completed else "FAIL", normal_gravity_g=1.,
                  ppo_completed_one_second_windows=completed, windows=results, full_reference=full)
    write(output / "native_replay.json", report)
    return report


def accept_pilot(asset, model, reference, starts, output, report, checkpoint, *, initial_replay=None):
    if initial_replay is not None:
        report.update(status=initial_replay["status"], reference_sha256=reference.sha256, shared_starts=starts.tolist(),
                      ppo_completed_one_second_windows=initial_replay["ppo_completed_one_second_windows"])
        write(output / "small_acceptance.json", report)
    for total in SMALL_RECOVERY_TOTALS:
        if report["status"] == "PASS" or report["updates"] >= total:
            continue
        start = report["updates"]
        stage = output / f"small_extension_{total:03d}"
        stage.mkdir()
        env = make_env(model, reference, starts, SMALL_WORLDS, 1.)
        report = diagnostics(env, stage / "ppo", SMALL_WORLDS, total - start, exercise_gravity=False,
                             resume=checkpoint, prior_updates=start)
        del env
        torch.cuda.empty_cache()
        checkpoint = stage / "ppo/latest.pt"
        replay = replay_pilot(asset, reference, starts, checkpoint, stage)
        report.update(status=replay["status"], reference_sha256=reference.sha256, shared_starts=starts.tolist(),
                      ppo_completed_one_second_windows=replay["ppo_completed_one_second_windows"],
                      checkpoint=str(checkpoint), replay=str(stage / "native_replay.json"))
        write(stage / "acceptance.json", report)
        write(output / "small_acceptance.json", report)
        print(f"Small pilot {total} updates {report['status']}: "
              f"{report['ppo_completed_one_second_windows']}/6 native windows", flush=True)
    if report["status"] != "PASS":
        raise RuntimeError("Cube1 small pilot failed the native replay check within the validation budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "small", "extend", "benchmark"), default="all")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    asset = load_object_asset("cube1")
    model = asset.load_model()
    reference, audit = load_cube1_reference(args.library, model)
    write(output / "reference_audit.json", audit)
    design = dict(task="Cube1 single-reference V1-D", clip=CLIP_ID, reference_sha256=reference.sha256,
                  phase_states=reference.num_states, full_control_intervals=reference.control_intervals,
                  observation_dims=757, action_dims=52, actor_hidden=[512,512,256], rollout=ROLLOUT,
                  reward_object_weight=.65, reward_hand_weight=.35,
                  explicit_contact_goal=False, contact_reward=False, timestep_s=.002, substeps=10,
                  training_gravity_ramp=GRAVITY_RAMP, evaluation_gravity=1.,
                  contacts_per_world=CONTACTS_PER_WORLD, constraints_per_world=CONSTRAINTS_PER_WORLD)
    write(output / "task_definition.json", design)
    if args.stage in ("all", "small"):
        starts = qualify(asset, reference, output)
        env = make_env(model, reference, starts, SMALL_WORLDS, 0.)
        report = diagnostics(env, output / "small_ppo", SMALL_WORLDS, SMALL_UPDATES, exercise_gravity=True)
        del env
        torch.cuda.empty_cache()
        checkpoint = output / "small_ppo/latest.pt"
        replay = replay_pilot(asset, reference, starts, checkpoint, output)
        accept_pilot(asset, model, reference, starts, output, report, checkpoint, initial_replay=replay)
    if args.stage == "extend":
        report = json.loads((output / "small_acceptance.json").read_text())
        if report["reference_sha256"] != reference.sha256:
            raise ValueError("The small validation run belongs to a different reference")
        starts = np.asarray(report["shared_starts"], dtype=np.int64)
        checkpoint = Path(report.get("checkpoint", output / "small_ppo/latest.pt"))
        accept_pilot(asset, model, reference, starts, output, report, checkpoint)
    if args.stage != "small":
        small = json.loads((output / "small_acceptance.json").read_text())
        if small["status"] != "PASS" or small["reference_sha256"] != reference.sha256:
            raise ValueError("4096-world timing requires the accepted Cube1 pilot")
        starts = np.asarray(small["shared_starts"], dtype=np.int64)
        env = make_env(model, reference, starts, 4096, BENCHMARK_GRAVITY)
        with torch.inference_mode():
            env.reset()
            zeros = torch.zeros((env.num_envs, 52), device=env.device)
            for _ in range(4):
                warmed = env.step(zeros)
                if bool(warmed.transition.numerical_failure.any() or warmed.contacts.overflow.any()):
                    raise RuntimeError("4096-world warmup had a physics failure")
        torch.cuda.synchronize()
        report = diagnostics(env, output / "benchmark_4096_ppo", 4096, 1, exercise_gravity=False)
        row = report["latest_row"]
        report.update(reference_sha256=reference.sha256, warmed_control_cycles=4,
                      seconds_per_update=report["transition_count"] / row["transitions_s"],
                      collection_seconds=row["collect_seconds"], optimization_seconds=row["ppo_update_seconds"])
        write(output / "benchmark_4096.json", report)
        print(f"4096 worlds: {report['seconds_per_update']:.3f} s for one PPO update", flush=True)


if __name__ == "__main__":
    main()
