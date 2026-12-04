"""Run the Cube1 PPO job with checkpoint reviews at synchronized update boundaries."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
from statistics import mean
from time import sleep

import numpy as np
import torch

from .assets import load_object_asset
from .baseline_3000 import GRAVITY_RAMP, SolverCapacity, gpu_log
from .cube1_reward_ab import shared_starts
from .cube1_tracking import ROLLOUT, SEED, make_env, replay_pilot
from .mdp import RewardConfig
from .ppo_train import PPOConfig, train
from .reference.cube1 import load_cube1_reference


WORLDS, UPDATES = 4096, 10_000
ARCHIVE_EVERY = 500
RECOVERY_EVERY = 10
REVIEWS = tuple(range(2000, UPDATES + 1, 1000))
HORIZONS = (50, 150, 400, 640)
SAMPLES_PER_UPDATE = WORLDS * ROLLOUT


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def copy_atomic(source, target):
    temporary = target.with_suffix(".tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(target)


def reward_settings(record):
    weights = record.get("object_term_weights")
    return RewardConfig(**{**record, "object_term_weights": tuple(weights) if weights is not None else None})


class CubeSolverCapacity(SolverCapacity):
    def __init__(self, env):
        self.overflow_bits = torch.zeros_like(env.batch._overflow)
        super().__init__(env)

    def observe(self):
        result = super().observe()
        # Warp flags stay set until the world resets at the control boundary.
        self.overflow_bits.bitwise_or_(self.batch._overflow)
        return result

    def clear(self):
        super().clear()
        with self.batch.stream():
            self.overflow_bits.zero_()

    def metrics(self):
        result = super().metrics()
        result["solver_overflow_bits"] = 0
        if result["solver_overflow_world_substeps"]:
            world_masks = self.overflow_bits.cpu().numpy()
            result["solver_overflow_bits"] = int(np.bitwise_or.reduce(world_masks, axis=None))
        return result


class Reviews:
    def __init__(self, root, asset, reference, starts, env, resume=False):
        self.root, self.asset, self.reference, self.starts, self.env = root, asset, reference, starts, env
        self.index = root / "evaluations.json"
        self.history = read(self.index) if resume and self.index.exists() else []
        self.decision_dir = root / "decisions"
        self.decision_dir.mkdir(exist_ok=True)
        self.best = read(root / "best.json")["rank"] if resume and (root / "best.json").exists() else None

    def state(self, phase, **values):
        write(self.root / "status.json", dict(phase=phase, updated_at=now(), target_updates=UPDATES,
             world_count=WORLDS, rollout=ROLLOUT, target_transitions=UPDATES * SAMPLES_PER_UPDATE, **values))

    def save_recovery(self, update, checkpoint, horizon, gravity):
        copy_atomic(checkpoint, self.root / "recovery.pt")
        write(self.root / "recovery.json", dict(update=update, checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
             horizon=horizon, gravity=gravity, reward=asdict(self.env.config.reward), updated_at=now()))

    def recent_training(self):
        path = self.root / "training/training_metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()[-100:]]
        fields = ("episode_length", "episode_drop_fraction", "positive_object_reward_fraction",
                  "object_position_m", "object_rotation_rad", "action_saturated", "learning_rate",
                  "diagnostic_kl", "left_residual_translation_p95_m", "right_residual_translation_p95_m",
                  "left_residual_rotation_p95_rad", "right_residual_rotation_p95_rad",
                  "solver_overflow_world_substeps", "numerical_failure")
        return {key: mean(row[key] for row in rows) for key in fields}

    def evaluate(self, update, checkpoint):
        report_dir = self.root / "evaluation" / f"update_{update:05d}"
        report_dir.mkdir(parents=True)
        replay = replay_pilot(self.asset, self.reference, self.starts, checkpoint, report_dir,
                              reward_config=self.env.config.reward)
        full = replay["full_reference"]["ppo"]
        zero = replay["full_reference"]["zero"]
        windows = [row["ppo"] for row in replay["windows"]]
        if any(row["numerical_failure"] or row["mid_episode_resets"] for row in [full, *windows]):
            raise RuntimeError(f"Numerically invalid 1g evaluation at update {update}")
        with np.load(report_dir / "native_full_ppo.npz", allow_pickle=False) as trace:
            quality = (trace["position_mm"][1:] <= 30) & (trace["rotation_deg"][1:] <= 30)
            prefix = int(np.cumprod(quality).sum())
        metrics = (full.get("observed_time_metrics") or {}).get("object", {})
        successful = sum(row["tracking_gate_pass"] for row in windows)
        completed = sum(row["complete"] for row in windows)
        row = dict(update=update, checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                   full_qualified=full["qualified_full_motion"], held_reference_intervals=full["observed_control_intervals"],
                   quality_prefix_intervals=prefix, zero_intervals=zero["observed_control_intervals"],
                   position_rmse_mm=metrics.get("position_mm", {}).get("rms"),
                   rotation_rmse_deg=metrics.get("rotation_deg", {}).get("rms"),
                   one_second_precision_pass=successful, one_second_completed=completed, window_count=len(windows),
                   failure=full["failure"], training_gravity_g=self.env.config.gravity,
                   horizon=self.env.config.horizon, evaluation_gravity_g=1., reward=asdict(self.env.config.reward),
                   training_latest_100=self.recent_training(), replay=str(report_dir / "native_replay.json"))
        rank = [int(full["qualified_full_motion"]), successful, prefix, full["observed_control_intervals"]]
        if self.best is None or rank > self.best:
            self.best = rank
            copy_atomic(checkpoint, self.root / "best.pt")
            write(self.root / "best.json", {**row, "rank": rank})
        self.history.append(row)
        write(self.index, self.history)
        write(report_dir / "review.json", row)
        return row

    def decision(self, row, horizon):
        update = row["update"]
        path = self.decision_dir / f"{update:05d}.json"
        self.state("review", update=update, horizon=horizon, training_gravity_g=self.env.config.gravity,
                   latest_evaluation=row, decision_path=str(path))
        while not path.is_file():
            sleep(3)
        decision = read(path)
        if decision["checkpoint_sha256"] != row["checkpoint_sha256"] or not decision["reason"].strip():
            raise ValueError("A review decision must identify the exact checkpoint and give its reason")
        next_horizon = decision.get("horizon", horizon)
        if next_horizon not in HORIZONS or not np.any(self.starts + next_horizon < self.reference.num_states):
            raise ValueError("The selected horizon does not fit the qualified Cube1 reference")
        current = asdict(self.env.config.reward)
        changes = decision.get("reward", {})
        if changes.keys() - current.keys():
            raise ValueError("A review changes an unknown reward field")
        reward = reward_settings({**current, **changes})
        self.env.config = replace(self.env.config, reward=reward)
        write(path.with_name(f"{update:05d}_applied.json"), dict(
            update=update, prior_horizon=horizon, next_horizon=next_horizon, prior_reward=current,
            next_reward=asdict(reward), reason=decision["reason"], applied_at=now(),
        ))
        return next_horizon

    def update(self, update, checkpoint, horizon, gravity):
        next_gravity = GRAVITY_RAMP.get(update, gravity)
        if update in REVIEWS:
            self.save_recovery(update, checkpoint, horizon, gravity)
            self.state("evaluating", update=update, horizon=horizon, training_gravity_g=gravity)
            row = self.evaluate(update, checkpoint)
            if update < UPDATES:
                horizon = self.decision(row, horizon)
        self.save_recovery(update, checkpoint, horizon, next_gravity)
        self.state("training", update=update, horizon=horizon, training_gravity_g=next_gravity)
        return horizon, next_gravity


def run(library, qualification, output, *, resume=False):
    root = output.resolve()
    root.mkdir(parents=True, exist_ok=resume)
    try:
        asset = load_object_asset("cube1")
        reference, audit = load_cube1_reference(library, asset.load_model())
        starts = shared_starts(qualification, reference)
        initial = RewardConfig()
        origin, horizon, gravity = 0, 50, GRAVITY_RAMP[0]
        checkpoint = None
        if resume:
            metadata = read(root / "recovery.json")
            last = json.loads((root / "training/training_metrics.jsonl").read_text().splitlines()[-1])
            origin, horizon, gravity = metadata["update"], metadata["horizon"], metadata["gravity"]
            if last["update"] > origin or read(root / "manifest.json")["reference_sha256"] != reference.sha256:
                raise ValueError("Resume needs matching reference data and no metrics newer than its checkpoint")
            checkpoint = root / "recovery.pt"
            if sha256(checkpoint.read_bytes()).hexdigest() != metadata["checkpoint_sha256"]:
                raise ValueError("The recovery file differs from its recorded checkpoint")
            # After a host crash, the checkpoint can be durable before the metric tail.
            if last["update"] < origin:
                incidents = root / "incidents"
                incidents.mkdir(exist_ok=True)
                write(incidents / f"metrics_gap_{origin:06d}.json", dict(
                    checkpoint_update=origin, checkpoint_sha256=metadata["checkpoint_sha256"],
                    last_logged_update=last["update"], missing_from_update=last["update"] + 1,
                    missing_through_update=origin, recorded_at=now(),
                ))
            initial = reward_settings(metadata["reward"])
        else:
            write(root / "reference_audit.json", audit)
            write(root / "manifest.json", dict(name="Cube1 PPO 10,000", task_label="双 Wuji 手 · Cube1 单轨迹跟踪",
                  reference_sha256=reference.sha256, clip=reference.recording, full_horizon=reference.control_intervals,
                  world_count=WORLDS, target_updates=UPDATES, target_transitions=UPDATES*SAMPLES_PER_UPDATE,
                  rollout=ROLLOUT, seed=SEED, save_every=ARCHIVE_EVERY, schedule=list(REVIEWS),
                  gravity_schedule=[dict(after_update=k, gravity_g=v) for k,v in GRAVITY_RAMP.items()],
                  reward=asdict(initial), started_at=now()))
        env = make_env(asset.load_model(), reference, starts, WORLDS, gravity, reward_config=initial)
        if horizon != env.config.horizon:
            with torch.inference_mode():
                env.set_curriculum(horizon, gravity)
        reviews = Reviews(root, asset, reference, starts, env, resume=resume)
        reviews.state("training", update=origin, horizon=horizon, training_gravity_g=gravity)
        milestones = set(range(RECOVERY_EVERY, UPDATES + 1, RECOVERY_EVERY)) | set(GRAVITY_RAMP) | set(REVIEWS)
        with gpu_log(root / "training_gpu.csv", append=resume):
            result = train(env, root / "training", UPDATES-origin,
                           PPOConfig(rollout=ROLLOUT, checkpoint_every=ARCHIVE_EVERY, gravity_conditioning=True),
                           resume=checkpoint, append_logs=resume, milestones=milestones,
                           evaluate_checkpoint=reviews.update, solver_capacity=CubeSolverCapacity(env))
        if result["transitions"] != UPDATES * SAMPLES_PER_UPDATE or len(reviews.history) != len(REVIEWS):
            raise RuntimeError("The formal run lacks complete updates or scheduled evaluations")
        reviews.state("complete", update=UPDATES, horizon=env.config.horizon, training_gravity_g=env.config.gravity)
    except BaseException as error:
        previous = read(root / "status.json") if (root / "status.json").exists() else {}
        write(root / "status.json", {**previous, "phase": "error", "error": str(error) or type(error).__name__,
                                    "updated_at": now()})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.library, args.qualification, args.output, resume=args.resume)
