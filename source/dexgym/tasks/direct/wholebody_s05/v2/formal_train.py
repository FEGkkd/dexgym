"""Run the signed S0-5 4096-by-8000 simulation experiment or its capacity probe."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch

from .....algorithms.supermimic.dex_reference.config import SuperMimicConfig
from ..p02.model import RobotModel
from ..v1.learning.qualification import LIMITS, REPORT_STEPS, summarize
from ..v1.learning.train import as_numbers, json_file
from ..v1.task.physics import ServoProfile, signature
from ..v1.task.scale_preflight import MODEL_MANIFEST, validate_assets
from .formal_catalog import OVERLAY_SHA, load_catalog
from .formal_learning import BalancedEnv, FormalEngine, FormalImagination
from .formal_physics import NativeSampledGeometry, SampledProjection, add_simulation_tolerance_argument
from .formal_task import FormalResidualTask


ENV_COUNTS = (64, 256, 1024, 2048, 4096)
SEED = 49
ITERATIONS = 8000
NAME = "S05-V1-B54-Generalist-4096Env-8000Iter"
C0_CHECKPOINT_SHA = "6bc979b4e520cad8310e69ace20967c1e8db0358139539a9f1be855a95a9a677"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def sha(file):
    with Path(file).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read(file):
    return json.loads(Path(file).read_bytes())


def append(file, data):
    with file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")


def config(horizon=8):
    return SuperMimicConfig(
        seed=SEED, max_iterations=ITERATIONS, buffer_steps=128, warmup_steps=66, wm_only_iters=500,
        utd=.5, wm_window=8, wm_batch=768, wm_batches=3, wm_hidden=(1280, 1280, 1280),
        pi_batch=384, horizon=horizon, critic_epochs=3, actor_bootstrap_weight=.65, max_step_reward=1.,
        isolate_wm_init=True, control_error_features=True, optimizer="fused-adam", gamma=.99, lam=.95,
        lr=1.1e-4, actor_lr=4e-5, action_noise=0., failure_head=False, amp=False,
        compile=False, compile_policy=False, profile_training=True, contact_weight=.2,
        contact_partial_intervals=True, contact_depth_weight=.03, wm_failure_frac=0.,
        log_interval=100, save_interval=500, lr_decay_iters=ITERATIONS,
    )


def config_identity():
    return sha256(json.dumps(config().to_dict(), sort_keys=True).encode()).hexdigest()


@torch.no_grad()
def world_model_witness(engine, count=512):
    """Numeric holdout cohort. Full technical qualification is assessed separately."""
    storage = engine.buffer
    window = storage.sample(count, window=8, holdout=True)
    src = window["env"]
    if not (src >= engine.env.train_end).all() or not window["physical_valid"].all():
        raise RuntimeError("The WM check did not obtain clean, independent Train holdout trajectories")
    adapter = engine.task
    state = origin = window["x"][:, 0]
    servo = window["aux"][:, 0]
    traces = {key: [] for key in ("state", "wm", "persistent", "constant_velocity", "servo_mae",
                                 "full", "eligible", "pinch")}
    for i in range(8):
        c = window["c"][:, i]
        applied = adapter.profile.applied_interval(servo, c)
        effective = applied.mean(1)
        task = adapter.task
        state, _ = engine.step_wm(state, effective, adapter.dynamics(state, task.sim_context[src], servo))
        servo_error = (window["applied"][:, i] - applied).abs().flatten(1).amax(-1)
        servo = applied[:, -1]
        memory = adapter.decode_memory(window["m"][:, i])
        fixed_velocity = torch.cat((origin[:, :54] + .02 * (i + 1) * origin[:, 54:], origin[:, 54:]), 1)
        for key, value in zip(traces, (window["x1"][:, i], state, origin, fixed_velocity, servo_error,
                                     window["full_step"][:, i], window["physical_valid"][:, i],
                                     adapter.current_goal(memory).pinch_active), strict=True):
            traces[key].append(value)
    rows = summarize(adapter.task.geometry, {k: torch.stack(v) for k, v in traces.items()})
    scores = [rows[str(h)]["comparisons"]["wm"][key] for h in REPORT_STEPS for key in LIMITS]
    thresholds = all(s and s["numeric_threshold_met"] and s["nonfinite_on_supported_cases"] == 0 for s in scores)
    return dict(evidence_kind="ACTUAL_MUJOCO_WM_HOLDOUT_NUMERIC", scored_horizons=rows,
                all_numeric_limits_met=bool(thresholds), requested_windows=count,
                source_role="TRAIN_WM_HOLDOUT", qualification=False)


class CampaignEngine(FormalEngine):
    """Keep stock learning math and emit observed training evidence."""

    def __init__(self, task, cfg, args):
        self.args = args
        self.seconds_last_collection = None
        self.eval_runner = None
        self.watchdog_task = None
        self.joint_start_updates = None
        best_path = args.output / "best-validation-receipt.json"
        self.best = read(best_path)["composite_p95_mm"] if args.resume and best_path.is_file() else None
        super().__init__(task, cfg, args.output, velocity_weight=args.wm_velocity_weight)
        if args.dashboard:
            self.env.report_collection = self.observe_collection

    def observe_collection(self, env):
        json_file(self.args.dashboard / "collection_progress.json", {
            "pid": os.getpid(), "recorded_at": timestamp(), "control_batches": env.common_step_counter,
            "physics_substeps": env.substeps, "complete_transitions": env.complete_transitions,
            "outer_iteration_in_progress": self.iteration + 1,
            "world_model_optimizer_steps": self.optimizer_steps["wm"],
            "actor_optimizer_steps": self.optimizer_steps["actor"],
            "critic_optimizer_steps": self.optimizer_steps["critic"],
        })

    def collect(self, steps):
        started = time.perf_counter()
        before = self.sim_steps
        result = super().collect(steps)
        self.seconds_last_collection = (self.sim_steps - before) / (time.perf_counter() - started)
        return result

    def policy_update(self):
        result = super().policy_update()
        if self.joint_start_updates is not None:
            delta = {name: self.optimizer_steps[name] - previous
                     for name, previous in self.joint_start_updates.items()}
            if all(count > 0 for count in delta.values()):
                completed = self.iteration + 1
                path = self.args.output / f"model_{completed}.pt"
                self.save(path, completed)
                json_file(self.args.output / f"joint_update_{completed}.json", {
                    "scope": "AUTHORIZED_CANDIDATE_SIMULATION_ONLY",
                    "pid": os.getpid(), "recorded_at": timestamp(), "learner_iteration": completed,
                    "actual_envs": self.env.num_envs, "horizon": self.cfg.horizon,
                    "actual_mujoco_substeps": self.env.substeps, "physics_transitions": self.sim_steps,
                    "optimizer_updates": dict(self.optimizer_steps), "optimizer_updates_this_resume": delta,
                    "gradient_norms": self.last_gradients, "metrics": as_numbers(result),
                    "checkpoint": path.name, "checkpoint_sha256": sha(path),
                })
                self.joint_start_updates = None
        return {**result, **{"updates_" + name: self.optimizer_steps[name]
                            for name in ("wm", "actor", "critic")}}

    def on_logged_iteration(self, completed, stats):
        if self.args.dashboard:
            append(self.args.dashboard / "training_metrics.jsonl", {
                "recorded_at": timestamp(), "learner_iteration": completed,
                "metrics": {**as_numbers(stats), "physics_transitions": self.sim_steps,
                            "physics_fps": self.seconds_last_collection, "num_envs": self.env.num_envs},
            })

    def save(self, path, next_iteration=None):
        super().save(path, next_iteration)
        if self.args.dashboard:
            append(self.args.dashboard.parent / "events.jsonl", {
                "timestamp": timestamp(), "event": "CHECKPOINT_SAVED", "checkpoint": Path(path).name,
                "iteration": next_iteration,
            })
        if (next_iteration and next_iteration % 1000 == 0 and Path(path).stem == f"model_{next_iteration}"
                and not self.args.probe and self.args.validation):
            self.validate(path, next_iteration)

    def validate(self, checkpoint, iteration):
        from .formal_eval import Evaluation
        if self.eval_runner is None:
            self.eval_runner = Evaluation(self.task.task.physics.robot, self.args.validation,
                                          self.args.library, self.args.workers,
                                          max_penetration_mm=self.args.max_penetration_mm)
        results = [self.eval_runner.run(self.actor, iteration, policy)
                   for policy in ("B0", "B54", "B14-mask", "B40-mask")]
        baseline, residual = results[:2]
        learned = self.optimizer_steps["actor"]
        accept = (learned > 0 and residual["scored_frames"] >= baseline["scored_frames"]
                  and residual["hard_failure_intervals"] <= baseline["hard_failure_intervals"])
        score = residual["world_fingertips_mm"]["worst_failed_composite"]["p95"]
        for row in results:
            row["prior_actor_optimizer_steps"] = learned
            row["training_scope"] = "TRAINED_ACTOR" if learned else "C0_UNTRAINED_ACTOR_REGRESSION"
            append(self.args.output / "evaluation_metrics.jsonl", row)
            if self.args.dashboard:
                append(self.args.dashboard / "evaluation_metrics.jsonl", row)
        if accept and score is not None and (self.best is None or score < self.best):
            self.best = score
            temporary = self.args.output / "best.tmp"
            shutil.copyfile(checkpoint, temporary)
            temporary.replace(self.args.output / "model_best.pt")
            json_file(self.args.output / "best-validation-receipt.json",
                      {"checkpoint": Path(checkpoint).name, "checkpoint_sha256": sha(checkpoint),
                       "iteration": iteration, "composite_p95_mm": score})
        if self.args.joint_continuation:
            self.report_prediction_gap(iteration)

    def report_prediction_gap(self, iteration):
        from ..v1.task.warp import WarpServo
        from .formal_c0_comparison import select_sources
        from .formal_c0_watchdog import compare_closed_loop
        starts = select_sources(self.env.catalog, 128, min_intervals=self.cfg.horizon)
        if self.watchdog_task is None:
            model = self.env.task.physics.robot
            backend = WarpServo(model, len(starts), ServoProfile())
            self.watchdog_task = FormalResidualTask(
                model, backend, self.env.task.guard,
                calibration=read(self.args.catalog / "manifest.json")["calibration"],
            )
        stats = compare_closed_loop(self.watchdog_task, self.env.catalog, starts, self.actor, self.wm,
                                    sampled_admission=True, horizon=self.cfg.horizon)
        json_file(self.args.output / f"prediction_gap_{iteration}.json", {
            "scope": "TRAIN_WM_HOLDOUT_DIAGNOSTIC_ONLY", "learner_iteration": iteration,
            "by_horizon": stats, "actor_imagination_horizon": self.cfg.horizon,
            "c0_formally_qualified": False,
        })


class QualificationGate:
    """A real WM gate never treats a scalar smoke update as full qualification."""

    def __init__(self, args, evidence):
        self.args = args
        self.evidence = evidence
        self.enabled = args.joint_continuation

    def __call__(self, engine):
        if engine is None:
            return self.enabled
        if not self.enabled:
            if engine.iteration < self.args.wm_only_through:
                return False
            path = self.args.wm_review
            if self.args.probe:
                return False
            receipt = read(path) if path and path.exists() else {}
            if (receipt.get("verdict") != "TECHNICAL_PASS"
                    or receipt.get("evidence") != self.evidence
                    or not receipt.get("independent_reviewer")
                    or receipt.get("config_sha256") != config_identity()
                    or not self.args.resume
                    or receipt.get("checkpoint_sha256") != sha(self.args.resume)):
                report = world_model_witness(engine)
                stem = f"wm_{engine.iteration + 1:04d}_review"
                json_file(self.args.output / f"{stem}.json", report)
                engine.save(self.args.output / f"{stem}.pt", engine.iteration + 1)
                raise RuntimeError("C0 evidence requires independent held-out, gradient and watchdog qualification")
            self.enabled = True
        return True


def setup(args):
    from ..v1.task.warp import WarpServo
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = RobotModel(args.model)
    profile = ServoProfile()
    identity = signature(model, profile)
    validate_assets(identity, MODEL_MANIFEST)
    train_manifest = read(args.catalog / "manifest.json")
    starts = [r for r in train_manifest["roots"] if r["frozen_five_frames"] >= 1000]
    held_roots = tuple(r["root"] for r in sorted(starts, key=lambda r: r["root"])[-2:])
    if len(held_roots) != 2:
        raise ValueError("Not enough independent Train roots for WM holdout")
    catalog, manifest = load_catalog(args.catalog, "cuda:0", split="Train", holdout_roots=held_roots)
    if list(model.names) != manifest["joint_names"]:
        raise ValueError("Named model and candidate library joints differ")
    if identity["sha256"] != manifest["servo_signature_sha256"]:
        raise ValueError("Runtime model/Servo signature differs from candidate evidence")
    geometry = NativeSampledGeometry(model, args.library, args.workers)
    guard = SampledProjection(model, "cuda:0", geometry, max_penetration_mm=args.max_penetration_mm)
    backend = WarpServo(model, args.envs, profile)
    task = FormalResidualTask(model, backend, guard, calibration=manifest["calibration"])
    env = BalancedEnv(task, catalog, seed=SEED, holdout_envs=max(4, args.envs // 16),
                      static_fraction=args.fixed_target_fraction)
    evidence = {"model": sha(args.model), "train_catalog": sha(args.catalog / "manifest.json"),
                "overlay": OVERLAY_SHA, "train_wm_holdout": list(held_roots),
                "servo": identity["sha256"], "geometry_library": sha(args.library)}
    if args.max_penetration_mm is not None:
        evidence["max_penetration_mm"] = args.max_penetration_mm
    gate = QualificationGate(args, evidence)
    adapter = FormalImagination(env, evidence=evidence, gate=gate,
                                joint_continuation=args.joint_continuation,
                                legacy_contact_resume=args.legacy_contact_resume)
    return adapter, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("model", "catalog", "library", "output"):
        parser.add_argument("--" + item, type=Path, required=True)
    parser.add_argument("--envs", type=int, default=4096, choices=ENV_COUNTS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dashboard", type=Path)
    parser.add_argument("--wm-review", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--preflight-receipt", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--wm-only-through", type=int, default=500)
    parser.add_argument("--wm-velocity-weight", type=float, default=1.)
    parser.add_argument("--fixed-target-fraction", type=float, default=0.)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--imagination-horizon", type=int, choices=(8, 16), default=8)
    parser.add_argument("--joint-continuation", action="store_true",
                        help="Resume the authorized post-C0 candidate experiment with joint updates")
    add_simulation_tolerance_argument(parser)
    args = parser.parse_args()
    resume_sha = sha(args.resume) if args.resume else None
    args.legacy_contact_resume = args.joint_continuation and resume_sha == C0_CHECKPOINT_SHA
    if args.joint_continuation and (args.probe or not args.resume or args.wm_review
                                    or args.wm_only_through != 1101 or args.max_penetration_mm != 3.):
        parser.error("Joint continuation requires a checkpoint, C0 boundary 1101 and the 3 mm simulation profile")
    if args.imagination_horizon == 16 and not args.joint_continuation:
        parser.error("The 16-step Actor horizon is authorized only for joint candidate continuation")
    if not args.probe and args.envs != 4096:
        parser.error("The authorized experiment uses 4096 actual worlds")
    if args.probe and args.dashboard:
        parser.error("Capacity probe records are separate from training metrics")
    if not args.probe:
        if not args.validation:
            parser.error("An isolated Validation catalog is required for periodic paired evaluation")
        preflight = read(args.preflight_receipt) if args.preflight_receipt else {}
        if (preflight.get("complete_experiment_preflight") is not True
                or preflight.get("actual_envs") != 4096
                or preflight.get("train_catalog") != sha(args.catalog / "manifest.json")
                or preflight.get("geometry_library") != sha(args.library)
                or preflight.get("validation_catalog") != sha(args.validation / "manifest.json")
                or preflight.get("model") != sha(args.model)
                or preflight.get("max_penetration_mm") != args.max_penetration_mm
                or preflight.get("config_sha256") != config_identity()):
            parser.error("The actual 4096 end-to-end preflight evidence is missing or mismatched")
    if (not 500 <= args.wm_only_through < ITERATIONS
            or (args.wm_only_through != 500 and (args.probe or not args.resume))):
        parser.error("A C0 extension must stay within the experiment budget and resume a real checkpoint")
    if (not 1. <= args.wm_velocity_weight <= 2.
            or (args.wm_velocity_weight != 1. and (args.probe or not args.resume))):
        parser.error("A bounded velocity loss adjustment requires a real C0 resume checkpoint")
    if not 0. <= args.fixed_target_fraction <= 1.:
        parser.error("Fixed-target fraction must be in [0, 1]")
    args.output.mkdir(parents=True, exist_ok=args.resume is not None)
    # The existing signed preflight binds the real physics and 8-step
    # capacity probe. This run verifies 16-step optimization on its first update.
    cfg = config(args.imagination_horizon)
    adapter, evidence = setup(args)
    resolved = {"experiment": NAME, "num_envs": args.envs, "observation_dim": adapter.policy_dim,
                "evidence": evidence, "supermimic": cfg.to_dict(), "training_actor_target": "SIMULATION_ONLY",
                "replay_resume": "fresh physical replay and preserved network, optimizer and generator state",
                "wm_only_through": args.wm_only_through,
                "wm_velocity_weight": args.wm_velocity_weight,
                "fit_fixed_target_fixture_fraction": args.fixed_target_fraction,
                "max_penetration_mm": args.max_penetration_mm,
                "candidate_hardware_authority": False, "pid": os.getpid(), "created_at": timestamp()}
    if args.joint_continuation:
        resolved["stage_policy"] = {
            "user_authorization": "S0-5 V1 Long Training Continuation",
            "scope": "AUTHORIZED_CANDIDATE_SIMULATION_ONLY", "c0_formally_qualified": False,
            "performance_gates_blocking": False, "legacy_1101_contact_profile_migration": args.legacy_contact_resume,
            "resume_checkpoint_sha256": resume_sha,
            "completed_iteration_ranges": {"C0": [1, 1101], "C1": [1102, 2000],
                                           "C2": [2001, 5000], "C3": [5001, 8000]},
            "imagination_forward_sampled_admission": True,
            "actor_imagination_horizon": cfg.horizon,
            "capacity_receipt_imagination_horizon": config().horizon,
        }
    json_file(args.output / "resolved_config.json", resolved)
    engine = CampaignEngine(adapter, cfg, args)
    if args.probe:
        before = time.perf_counter()
        stats = engine.collect(12)
        wm_metrics = engine.fit_world_model()
        probe_holdout = world_model_witness(engine, count=32)
        policy_metrics = engine.policy_update()
        torch.cuda.synchronize()
        checkpoint = args.output / "probe_checkpoint.pt"
        engine.save(checkpoint, 0)
        expected = engine.actor(engine.obs[:8]).detach()
        engine.load(checkpoint)
        torch.testing.assert_close(expected, engine.actor(engine.obs[:8]).detach(), rtol=0, atol=0)
        json_file(args.output / "optimizer_probe.json", {
            "experiment_scope": "PRE_FLIGHT_CAPACITY_ONLY",
            "actual_envs": args.envs, "actual_physics_transitions": engine.sim_steps,
            "world_model_updates": engine.optimizer_steps["wm"],
            "actor_updates": engine.optimizer_steps["actor"], "critic_updates": engine.optimizer_steps["critic"],
            "elapsed_s": time.perf_counter() - before, "allocated_replay_bytes": engine.buffer.allocated_bytes,
            "cuda_free_MiB": torch.cuda.mem_get_info()[0] / 2**20,
            "cuda_pytorch_peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
            "checkpoint_sha256": sha(checkpoint), "actor_checkpoint_reload_exact": True,
            "config_sha256": config_identity(),
            "collection": as_numbers(stats), "wm": as_numbers(wm_metrics),
            "heldout_probe": probe_holdout, "optimizer_smoke": as_numbers(policy_metrics),
            "excitation": engine.env.report_exploration(), "evidence": evidence,
        })
        return
    if args.resume:
        engine.load(args.resume)
        if args.joint_continuation:
            if (not 1101 <= engine.iteration <= ITERATIONS
                    or (args.legacy_contact_resume and engine.iteration != 1101)):
                raise ValueError("Joint continuation checkpoint is outside the authorized iteration range")
            engine.joint_start_updates = {name: engine.optimizer_steps[name] for name in ("wm", "actor", "critic")}
    else:
        engine.save(args.output / "model_0.pt", 0)
    engine.learn()


if __name__ == "__main__":
    main()
