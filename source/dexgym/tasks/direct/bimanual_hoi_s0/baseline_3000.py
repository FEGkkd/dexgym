"""Run the frozen V1-D 1,024-world PPO baseline and its evaluation schedule."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch

from .env import ASSET_ID, REFERENCE_PATH, EnvConfig, TrackingEnv
from .mdp import ACTION_DIM, NORMAL_GRAVITY_STAGES, OBSERVATION_DIM, promote
from .ppo_train import POLICY_CONTRACT, PPOConfig, start_ids, train

WORLDS = 1024
UPDATES = 3000
ROLLOUT = 64
SEED = 49
SAVE_EVERY = 500
FROZEN_COMMIT = "4ce6699c236ebfce57a1002b7c950f8f5c658e42"
REFERENCE_SHA = "703f43756d434611830e93815ea4b015bf48adb7e6e7dacf8ce55d3a4c5fdf33"
HISTORICAL_SHA = "71547546682214e82e5adc5a686be194a0138d6e6de455a4cae1b08114fa28be"
PACKAGE = "dexgym.tasks.direct.bimanual_hoi_s0"
WINDOWS = {
    50: (0, 50, 300, 600, 900, 1100),
    150: (0, 50, 300, 500, 700, 1000),
    400: (0, 50, 180, 350, 580, 800),
}
SCHEDULE = {
    0: (50, 150), 100: (50,), 300: (50,), 500: (50, 150),
    1000: (150, 400), 1500: (150, 400), 2000: (400,),
    2500: (400,), 3000: (50, 150, 400),
}
RENDER_AT = {0, 500, 1000, 1500, 2000, 2500, 3000}


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def check_frozen_source():
    task = Path("source/dexgym/tasks/direct/bimanual_hoi_s0")
    files = [task / file for file in ("env.py", "mdp.py", "sim_batch.py", "assets/object_assets.py")]
    versions = {}
    for path in files:
        old = subprocess.check_output(["git", "show", f"{FROZEN_COMMIT}:{path.as_posix()}"])
        digest = checksum(path)
        if sha256(old).hexdigest() != digest:
            raise ValueError(f"Frozen source differs: {path}")
        versions[str(path)] = digest
    if checksum(REFERENCE_PATH) != REFERENCE_SHA:
        raise ValueError("Frozen Reference SHA-256 differs")
    if (OBSERVATION_DIM, ACTION_DIM, POLICY_CONTRACT) != (757, 52, "v1d_pose_tracking_757"):
        raise ValueError("Frozen policy contract differs")
    return versions


class SolverCapacity:
    """Read real solver usage before reset, using the simulator's CUDA stream."""

    def __init__(self, env):
        import warp as wp

        self.batch = env.batch
        self.constraints = wp.to_torch(self.batch.data.nefc)
        self.peak = torch.zeros(3, dtype=torch.int32, device=env.device)
        self.original = self.batch._contacts
        self.batch._contacts = self.observe

    def observe(self):
        result = self.original()
        self.peak[0] = torch.maximum(self.peak[0], self.batch._nacon.to(torch.int32).max())
        self.peak[1] = torch.maximum(self.peak[1], self.constraints.to(torch.int32).max())
        self.peak[2] += (self.batch._overflow.reshape(self.batch.num_envs, -1) != 0).any(-1).sum()
        return result

    def clear(self):
        with self.batch.stream():
            self.peak.zero_()

    def metrics(self):
        contacts, constraints, overflows = self.peak.tolist()
        return dict(solver_peak_global_contacts=contacts, solver_peak_world_constraints=constraints,
                    solver_overflow_world_substeps=overflows)


@contextmanager
def gpu_log(path):
    with path.open("w", encoding="utf-8") as stream:
        child = subprocess.Popen([
            "nvidia-smi", "--query-gpu=timestamp,name,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits", "--loop-ms=1000",
        ], stdout=stream, stderr=subprocess.STDOUT)
        try:
            yield
        finally:
            child.terminate()
            child.wait(timeout=15)


def make_env(qualification):
    q = read(qualification)
    for backend in ("native", "warp"):
        if q[backend]["status"] != "PASS" or q[backend]["reference_sha256"] != REFERENCE_SHA:
            raise ValueError("Native and Warp qualifications must both identify the frozen Reference")
    starts = start_ids(qualification, 50, "cuda:0")
    for stage in NORMAL_GRAVITY_STAGES:
        eligible = start_ids(qualification, stage.horizon, "cuda:0")
        if not np.array_equal(eligible, starts[starts + stage.horizon < 1233]):
            raise ValueError(f"Curriculum eligibility changed for {stage.horizon} controls")
    env = TrackingEnv(EnvConfig(num_envs=WORLDS, seed=SEED, horizon=50, gravity=1.0), qualified_frames=starts)
    if (env.config.reward.object_weight, env.config.reward.hand_weight) != (.65, .35):
        raise ValueError("Frozen reward weights differ")
    if env.model.opt.timestep != .002 or len(env.batch.layout.object_geom_ids) != 165:
        raise ValueError("Frozen physical scene differs")
    return env


def sample_preflight(root, qualification, frozen):
    scan = read(root / "preflight_physics" / "gpu_scaling_benchmark.json")
    if not any(row["worlds"] == WORLDS and row["status"] == "PASS" for row in scan["rows"]):
        raise RuntimeError("The live 1,024-world physics sweep did not pass")
    env = make_env(qualification)
    with gpu_log(root / "preflight_gpu.csv"):
        result = train(env, root / "preflight_ppo", 2, PPOConfig(rollout=ROLLOUT, checkpoint_every=SAVE_EVERY),
                       solver_capacity=SolverCapacity(env))
    rows = [json.loads(row) for row in (root / "preflight_ppo" / "training_metrics.jsonl").read_text().splitlines()]
    capacity = dict(global_contact_slots=len(env.batch._dist), constraints_per_world=env.config.constraints_per_world,
                    peak_global_contacts=max(row["solver_peak_global_contacts"] for row in rows),
                    peak_world_constraints=max(row["solver_peak_world_constraints"] for row in rows),
                    overflow_world_substeps=sum(row["solver_overflow_world_substeps"] for row in rows))
    with (root / "preflight_gpu.csv").open(encoding="utf-8") as stream:
        sampled = [row.split(",") for row in stream if len(row.split(",")) == 6]
    if not sampled:
        raise RuntimeError("No physical GPU memory readings were collected")
    speed = rows[-1]["transitions_s"]
    report = dict(status="PASS", frozen_source=frozen, world_count=WORLDS, rollout=ROLLOUT, probe_updates=2,
                  probe_transitions=result["transitions"], gpu=sampled[-1][1].strip(),
                  total_vram_mib=int(sampled[-1][2]), peak_device_vram_used_mib=max(int(x[3]) for x in sampled),
                  minimum_device_vram_free_mib=min(int(x[4]) for x in sampled),
                  physics_screen_transitions_s=scan["rows"][0]["control_transitions_s"], ppo_transitions_s=speed,
                  planning_hours=WORLDS * ROLLOUT * UPDATES / speed / 3600, capacity=capacity, time=now())
    if (capacity["overflow_world_substeps"] or capacity["peak_global_contacts"] >= capacity["global_contact_slots"]
            or capacity["peak_world_constraints"] >= capacity["constraints_per_world"]):
        raise RuntimeError(f"Contact capacity exhausted: {capacity}")
    write(root / "preflight.json", report)


def matched_accuracy(report):
    position = report["mean_matched_position_rmse_improvement_mm"]
    rotation = report["mean_matched_rotation_rmse_improvement_deg"]
    return (position is not None and rotation is not None and position >= -1 and rotation >= -1
            and (position > 0 or rotation > 0))


def physical_bounds(report):
    for window in report["windows"]:
        trial = window["policy"]
        metrics = trial["observed_time_metrics"]
        values = (metrics["wrist_command_residual_mm"]["maximum"],
                  metrics["wrist_command_residual_deg"]["maximum"],
                  *metrics["max_penetration_mm"].values()) if metrics else (None,) * 5
        if (any(value is None for value in values) or values[0] > 20.001 or values[1] > 10.001
                or max(values[2:]) > 25.0 or (trial["failure"] or {}).get("command_infeasible")):
            return False
    return True


class EvaluationSchedule:
    def __init__(self, root, qualification):
        self.root = root
        self.qualification = qualification
        self.index_path = root / "evaluations.json"
        self.history = []
        self.best = None

    def state(self, phase, **fields):
        write(self.root / "status.json", dict(phase=phase, updated_at=now(), target_updates=UPDATES, **fields))

    def command(self, module, args, log, *, render=False):
        command = ["bash", "scripts/supermimic/host.sh", "-m", PACKAGE + "." + module, *map(str, args)]
        with log.open("w", encoding="utf-8") as stream:
            if render:
                command = ["env", "MUJOCO_GL=egl", *command]
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)

    def evaluate(self, update, checkpoint, horizon):
        self.state("evaluating", update=update, horizon=horizon)
        directory = self.root / "evaluation" / f"update_{update:04d}"
        directory.mkdir(parents=True)
        common = ["--qualification", self.qualification, "--checkpoint", checkpoint, "--device", "cpu"]
        full = directory / "full"
        self.command("ppo_evaluate", [*common, "--horizon", 1232, "--output", full,
                      *(["--suite"] if update in (0, UPDATES) else [])], directory / "full.log")
        full_report = read(full / "policy_evaluation.json")
        policy = full_report["cases"]["e2_policy"]
        with np.load(full / "e2_policy.npz", allow_pickle=False) as trace:
            quality = ((trace["position_mm"][1:] <= 30.0) & (trace["rotation_deg"][1:] <= 30.0))
            prefix = int(np.cumprod(quality.astype(np.int8)).sum())
        observation = policy["observed_time_metrics"]
        errors = observation["object"] if observation else {}
        rank = (int(policy["qualified_full_motion"]), prefix, policy["observed_control_intervals"],
                -sum((errors.get(key, {}).get("rms") or 0) / 30 for key in ("position_mm", "rotation_deg")))

        reports = {}
        targets = (*SCHEDULE[update], *((horizon,) if horizon in WINDOWS and update > 0 else ()))
        for length in sorted(set(targets)):
            folder = directory / f"window_{length}"
            self.command("ppo_evaluate", [*common, "--horizon", length, "--fixed-starts", *WINDOWS[length],
                          "--output", folder], directory / f"window_{length}.log")
            reports[length] = read(folder / "curriculum_evaluation.json")
        next_horizon = horizon
        if update > 0 and horizon in reports:
            current = reports[horizon]
            i = list(WINDOWS).index(horizon)
            next_horizon = NORMAL_GRAVITY_STAGES[promote(
                NORMAL_GRAVITY_STAGES, i, completed=current["completed_by_policy"], evaluated=current["evaluated_windows"],
                improved_over_zero=matched_accuracy(current), numerically_valid=bool(current["policy_numerically_valid"]),
                physical_and_bounded=physical_bounds(current),
            )].horizon
        promoted = update < UPDATES and next_horizon != horizon
        row = dict(update=update, time=now(), horizon=horizon, next_horizon=next_horizon if promoted else horizon,
                   held_reference_intervals=policy["observed_control_intervals"], quality_prefix_intervals=prefix,
                   zero_intervals=full_report["cases"]["e1_zero"]["observed_control_intervals"],
                   full_qualified=policy["qualified_full_motion"], failure=policy["failure"],
                   position_rmse_mm=errors.get("position_mm", {}).get("rms"),
                   rotation_rmse_deg=errors.get("rotation_deg", {}).get("rms"),
                   checkpoint_sha256=full_report["checkpoint_sha256"], new_best=False,
                   windows={length: {key: report[key] for key in (
                       "completed_by_policy", "evaluated_windows", "successful_by_policy",
                       "mean_matched_position_rmse_improvement_mm", "mean_matched_rotation_rmse_improvement_deg",
                   )} for length, report in reports.items()})
        if update > 0 and (self.best is None or rank > self.best):
            self.best = rank
            destination = self.root / "best.pt"
            temporary = destination.with_suffix(".tmp")
            shutil.copyfile(checkpoint, temporary)
            temporary.replace(destination)
            row["new_best"] = True
            write(self.root / "best.json", row)
        self.history.append(row)
        write(self.index_path, self.history)

        if update in RENDER_AT:
            try:
                self.command("ppo_render", ["--evaluation", full, "--output", full / "videos"],
                             directory / "render.log", render=True)
                row["video"] = f"/video/{update}"
            except subprocess.CalledProcessError:
                row["video_error"] = "Render failed. See render.log."
            write(self.index_path, self.history)
        self.state("training", update=update, horizon=next_horizon)
        return next_horizon


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    root, qualification, historical = (x.resolve() for x in (args.root, args.qualification, args.historical))
    root.mkdir(parents=True, exist_ok=True)
    evaluator = EvaluationSchedule(root, qualification)
    try:
        frozen = check_frozen_source()
        if checksum(historical) != HISTORICAL_SHA:
            raise ValueError("Historical 200-update checkpoint SHA differs")
        if args.preflight_only:
            evaluator.state("preflight", update=0, horizon=50)
            sample_preflight(root, qualification, frozen)
            evaluator.state("ready", update=0, horizon=50)
            return
        preflight = read(root / "preflight.json")
        if preflight["status"] != "PASS" or preflight["frozen_source"] != frozen:
            raise ValueError("Successful preflight for this frozen source is required")
        config = PPOConfig(rollout=ROLLOUT, checkpoint_every=SAVE_EVERY)
        write(root / "manifest.json", dict(
            name="V1-D Baseline-3000", source_commit=FROZEN_COMMIT, world_count=WORLDS, target_updates=UPDATES,
            target_transitions=WORLDS * ROLLOUT * UPDATES, rollout=ROLLOUT, seed=SEED, gravity=1.0,
            save_every=SAVE_EVERY, schedule=list(SCHEDULE), frozen_source=frozen, started_at=now(),
            reference_sha256=REFERENCE_SHA, historical_checkpoint_sha256=HISTORICAL_SHA,
            observation_dim=OBSERVATION_DIM, action_dim=ACTION_DIM, policy_contract=POLICY_CONTRACT,
            orchestration_sha256=checksum(Path(__file__)), learner_sha256=checksum(Path(__file__).with_name("ppo_train.py")),
            gpu=preflight["gpu"],
        ))
        evaluator.evaluate(0, historical, 50)
        env = make_env(qualification)
        with gpu_log(root / "training_gpu.csv"):
            result = train(env, root / "training", UPDATES, config, milestones=tuple(SCHEDULE),
                           evaluate_checkpoint=evaluator.evaluate, solver_capacity=SolverCapacity(env))
        if result["update"] != UPDATES or result["transitions"] != UPDATES * WORLDS * ROLLOUT:
            raise RuntimeError("PPO sample budget was not fulfilled")
        evaluator.state("complete", update=UPDATES, horizon=env.config.horizon, transitions=result["transitions"])
    except (Exception, KeyboardInterrupt) as error:
        evaluator.state("error", error=str(error), error_type=type(error).__name__)
        raise


if __name__ == "__main__":
    main()
