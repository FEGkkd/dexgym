"""Run the versioned, from-scratch Cube1 online SuperMimic experiment."""

import argparse
from collections import deque
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, time

import numpy as np
import torch

from dexgym.algorithms.supermimic.dex_reference.config import SuperMimicConfig

from ..mdp import (OBSERVATION_DIM, OBSERVATION_DIM_WITHOUT_SURFACE, HandObjectTerminationConfig,
                   RewardConfig, TerminationConfig)
from .adaptive_reset import enable_full_reference
from .config import R0_REWARD, make_physical_env
from .contact_repair import identity as scene_identity, open_scene
from .online_dynamics import OnlineDynamics, fit_prefill_normalizers
from .online_engine import OnlineCubeEngine
from .online_observation import migrate_actor_state, v1g_actor_metadata
from .online_physical_checkpoint import capture_physical_checkpoint, restore_physical_checkpoint
from .online_replay import OnlineReplay
from .online_task_version import apply_reward_revision, prepare_reward_revision
from .train import LIBRARY, module_hash
from .wm_breakdown import WorldModelBreakdown

FORMAL_ITERATIONS = tuple(range(5000, 50001, 1500))
WARMUP_ITERATION = int(os.environ.get("DEXGYM_WM_WARMUP_ITERS", 500))  # world-model-only iterations from scratch
TASK_VERSION = "Task-R0"
WATCHDOG_REFRESH = 25
WATCHDOG_REPAIR_LIMIT = 150


def write_json(path, value):
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False, indent=2, default=json_metadata) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def json_metadata(value):
    if isinstance(value, (Path, torch.device, torch.dtype)):
        return str(value)
    raise TypeError(f"Cannot serialize experiment metadata of type {type(value).__name__}")


def hash_file(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


# After a warm start onto a new clip, adapt the world model alone until DEXGYM_WM_ONLY_UNTIL (absolute iteration).
_WM_ONLY_UNTIL = int(os.environ.get("DEXGYM_WM_ONLY_UNTIL", 0))


def sha256_stream(stream):
    digest = sha256()
    for chunk in iter(lambda: stream.read(8 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def config(smoke, seed, *, iterations=50000):
    return SuperMimicConfig(
        seed=seed, max_iterations=2 if smoke else iterations, buffer_steps=48 if smoke else 1000,
        warmup_steps=16 if smoke else 64, utd=.5, wm_only_iters=1 if smoke else WARMUP_ITERATION,
        wm_window=8, wm_batch=16 if smoke else 1024, wm_batches=5,
        wm_hidden=(2048, 2048, 2048), wm_failure_frac=0., contact_weight=0.,
        pi_batch=8 if smoke else 1024, horizon=16, actor_bootstrap_weight=.65,
        critic_epochs=5, critic_minibatches=4, gamma=.99, lam=.95,
        lr=.0002, actor_lr=.0001, critic_lr=.0002, optimizer="fused-adam",
        action_noise=.1, failure_warmup_iters=0, amp=False, compile=False,
        compile_policy=False, profile_training=True, log_interval=1,
    )


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(item) for item in value)
    return value


def get_rng():
    algorithm, keys, offset, gaussian, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(algorithm, keys.tolist(), offset, gaussian, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state["python"])
    algorithm, keys, offset, gaussian, cached = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), offset, gaussian, cached))
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def metrics(result):
    names = tuple(name for name, value in result.items() if isinstance(value, torch.Tensor))
    if not names:
        return dict(result)
    data = torch.stack([result[name].double() for name in names]).tolist()
    return dict(result) | {name: (int(value) if not result[name].is_floating_point() else value)
                           for name, value in zip(names, data, strict=True)}


def average(updates):
    summaries = {}
    for name, first in updates[0].items():
        values = torch.stack([entry[name] for entry in updates])
        summaries[name] = values.mean() if first.is_floating_point() else values.sum()
    return summaries


def pointers(output):
    return output / "latest_checkpoint.json"


def _trained_reward(identity):
    """The reward the learner optimized: the registered reward with Cube1 training-only changes applied."""
    reward, scale = identity["reward"], identity.get("smoothness_scale")
    transfer = identity.get("cube1_contact_transfer")
    if transfer is not None:
        reward = dict(reward, penetration_persistent_penalty=transfer["penetration_at_3mm"],
                      penetration_immediate_penalty=transfer["penetration_at_5mm"])
    penetration = identity.get("penetration_penalty")
    if penetration is not None:
        reward = dict(reward, penetration_persistent_penalty=penetration["at_3mm"],
                      penetration_immediate_penalty=penetration["at_5mm"])
    if scale is None:
        return reward
    return dict(reward, action_rate_weight=reward["action_rate_weight"] * scale,
                action_acceleration_weight=reward["action_acceleration_weight"] * scale)


def _replay_scratch(output):
    """Optional private scratch filesystem for uncompressed replay only."""
    path = os.environ.get("DEXGYM_REPLAY_SCRATCH")
    if not path:
        return output
    scratch = Path(path)
    if not scratch.is_absolute() or not scratch.is_dir():
        raise ValueError("DEXGYM_REPLAY_SCRATCH requires a private absolute directory")
    return scratch


def load_checkpoint(output, path, identity, device, *, exact_run=False):
    use_latest = path == "latest"
    if use_latest:
        current = json.loads(pointers(output).read_text(encoding="utf-8"))
        path = output / current["checkpoint"]
        if hash_file(path) != current["sha256"]:
            raise ValueError("Latest checkpoint SHA-256 differs from its saved pointer")
    else:
        path = Path(path)
    if exact_run and path.resolve().parent != output.resolve():
        raise ValueError("V1-G exact resume requires a checkpoint in the original output directory")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    source_identity = payload["identity"]
    if payload["schema"] != 1:
        raise ValueError("Unsupported online checkpoint schema")
    if exact_run and (source_identity != identity or payload["task_version"] != identity["task_version"]
                      or payload["reward_config"] != _trained_reward(identity)):
        differing = sorted(key for key in set(source_identity) | set(identity)
                           if source_identity.get(key) != identity.get(key))
        if payload["reward_config"] != _trained_reward(identity):
            differing.append("reward_config")
        raise ValueError("V1-G exact resume requires the same run, actor architecture and task fingerprint "
                         f"(differing identity keys: {differing})")
    identity = dict(identity) | {"fresh_initialization": source_identity["fresh_initialization"]}
    if source_identity != identity:
        source_contract = {key: value for key, value in identity.items() if key != "actor_observation_dim"}
        if (identity.get("actor_observation_dim") != OBSERVATION_DIM_WITHOUT_SURFACE
                or source_identity != source_contract or use_latest):
            raise ValueError("Checkpoint cannot resume with a different physical or training contract. "
                             "Use --initialize-from to start a task revision with fresh replay.")
        if (output.resolve() == path.parent.resolve() or pointers(output).exists()
                or (output / "training_metrics.jsonl").exists()):
            raise ValueError("Choose a fresh output directory for the observation revision")
    sidecar = path.parent / payload["replay"]["file"]
    if hash_file(sidecar) != payload["replay"]["sha256"]:
        raise ValueError("Online replay archive SHA-256 differs from checkpoint")
    with TemporaryDirectory(prefix=".replay-restore-", dir=_replay_scratch(output)) as folder:
        raw = Path(folder) / "replay.pt"
        subprocess.run(["zstd", "-q", "-d", "-f", str(sidecar), "-o", str(raw)], check=True)
        replay = OnlineReplay.load(raw, device=device, identity=source_identity)
    return payload, replay


def initialize_from_checkpoint(engine, path, identity):
    """Reuse actor and D0 weights and their normalizers for a new task experiment."""
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = payload["engine"]
    if payload["schema"] != 1 or state["task_id"] != engine.task.task_id:
        raise ValueError("Expected a V1-F online learner checkpoint")
    source_physical = payload["identity"]["physical"]
    expected = identity["physical"]
    same_scene = all(value == source_physical.get(name) for name, value in expected.items()
                     if name not in ("num_envs", "termination"))
    if not same_scene or RewardConfig(**payload["reward_config"]) != engine.task.reward_config:
        raise ValueError("Warm start requires the same scene, reference, controls and R0 reward")
    weights = state["modules"]["actor"]
    source_width = weights["norm.mean"].numel()
    if source_width == OBSERVATION_DIM and engine.actor.observation_dim == OBSERVATION_DIM_WITHOUT_SURFACE:
        weights = migrate_actor_state(weights)
    engine.actor.load_state_dict(weights)
    engine.wm.load_state_dict(state["modules"]["wm"])
    return dict(source_checkpoint=str(path.resolve()), source_sha256=hash_file(path),
                origin_iteration=state["iteration"], source_task_version=payload["task_version"],
                source_actor_observation_dim=source_width, actor_observation_dim=engine.actor.observation_dim,
                restored_modules=["actor", "wm"], fresh_modules=["critic", "fail_head"], optimizer="fresh")


def applied_disturbances(env):
    """What the simulator really carries now: friction of the running episodes and the active pushes and twists."""
    out = {}
    if getattr(env, "domain", None) is not None:
        friction = .7 * env.domain.factors[:, 0]  # the hand geoms have contact priority
        out["friction_min_mean_max"] = [float(x) for x in (friction.min(), friction.mean(), friction.max())]
        for name, unit in (("finger_friction", .7), ("finger_stiffness", 1.), ("joint_friction", 180. / 3.141592653589793)):
            value = getattr(env.domain, name, None)
            if value is not None:
                out[f"{name}_min_mean_max"] = [round(unit * float(x), 3) for x in (value.min(), value.mean(), value.max())]
        if os.environ.get("DEXGYM_GAP_RAMP"):
            out["gap_level"] = [float(env.perception.gap), float(env.domain.gap)]
        if getattr(env.domain, "block_edges", None) is not None:
            out["block_edge_change_mm_min_mean_max"] = [[float(x) for x in (e.min(), e.mean(), e.max())] for e in env.domain.block_edges.T]
    if getattr(env, "unmodelled", None) is not None:
        out["left_out_of_world_model"] = float(env.unmodelled.float().mean())
    wrench = getattr(env.batch, "training_object_wrench", None)
    if wrench is not None:
        force, torque = wrench[:, :3].norm(dim=-1), wrench[:, 3:].norm(dim=-1)
        out.update(pushed_share=float((force + torque > 0).float().mean()), max_force_n=float(force.max()),
                   max_torque_nm=float(torque.max()))
    return out


def save_averaged_actor(output, stem, engine, metadata):
    if engine.averaged_actor is not None:  # DEXGYM_AVERAGED_ACTOR
        torch.save({"metadata": metadata, "actor_state_dict": engine.averaged_actor_state()}, output / (stem + ".averaged.actor.pt"))


def save_light_checkpoint(output, engine, identity, prefill, totals, watchdog, hold, *, milestone, evaluation_pending=None):
    """DEXGYM_LIGHT_CKPT=1: no replay sidecar (not resumable, warm-startable); learner state only at the last
    iteration, actor bundle at every save. Saves take seconds instead of minutes and ~6 MB instead of ~10 GB."""
    iteration = engine.iteration
    stem = f"checkpoint_{iteration:05d}" if milestone else f"recovery_{iteration:05d}"
    # DEXGYM_LIGHT_LEARNER_EVERY=N: also keep the learner state (~300 MB) at every multiple of N, so a run that
    # stops early can be warm-started close to where it was.
    every = int(os.environ.get("DEXGYM_LIGHT_LEARNER_EVERY", 0))
    final = iteration >= engine.cfg.max_iterations or bool(every and milestone and iteration % every == 0)
    actor_bundle = output / (stem + ".actor.pt")
    if "actor_architecture" in identity:
        metadata = v1g_actor_metadata(identity, iteration)
        actor_state = {name: tensor.detach().cpu().clone()
                       for name, tensor in engine.state_dict()["modules"]["actor"].items()}
        torch.save({"metadata": metadata, "actor_state_dict": actor_state}, actor_bundle)
        save_averaged_actor(output, stem, engine, metadata)
    checkpoint = output / (stem + ".pt")
    if final:
        state = dict(
            schema=1, identity=identity, reward_config=asdict(engine.task.reward_config),
            task_version=engine.task_version,
            engine=cpu_tree(engine.state_dict()), physical=capture_physical_checkpoint(engine.env),
            rng=get_rng(), prefill=prefill, totals=totals, replay=None,
            evaluation_pending=False, watchdog=list(watchdog), watchdog_hold=hold,
        )
        torch.save(state, checkpoint)
    write_json(pointers(output), dict(iteration=iteration, checkpoint=checkpoint.name if final else None,
                                      replay=None, milestone=milestone, light=True,
                                      actor={"file": actor_bundle.name}))
    return actor_bundle if not final else checkpoint


def save_checkpoint(output, engine, identity, prefill, totals, watchdog, hold, *, milestone, evaluation_pending=None):
    if os.environ.get("DEXGYM_LIGHT_CKPT") == "1":
        return save_light_checkpoint(output, engine, identity, prefill, totals, watchdog, hold,
                                     milestone=milestone, evaluation_pending=evaluation_pending)
    iteration = engine.iteration
    stem = f"checkpoint_{iteration:05d}" if milestone else f"recovery_{iteration:05d}"
    checkpoint = output / (stem + ".pt")
    sidecar = output / (stem + ".replay.pt.zst")
    if milestone and checkpoint.exists():
        raise FileExistsError(checkpoint)
    pointer = pointers(output)
    previous = json.loads(pointer.read_text(encoding="utf-8")) if pointer.exists() else {}
    scratch = _replay_scratch(output)
    temp_raw = scratch / ("." + stem + ".replay.pt")
    temp_sidecar = output / ("." + sidecar.name + ".tmp")
    temp_checkpoint = output / ("." + checkpoint.name + ".tmp")
    actor_bundle = output / (stem + ".actor.pt")
    temp_actor = output / ("." + actor_bundle.name + ".tmp")
    retained_bytes = engine.buffer.capacity_bytes * engine.buffer.size / engine.buffer.capacity
    split = scratch.stat().st_dev != output.stat().st_dev
    if split and shutil.disk_usage(scratch).free < 1.1 * retained_bytes + (512 << 20):
        raise OSError("Insufficient replay scratch space")
    if shutil.disk_usage(output).free < ((0 if split else 2.1 * retained_bytes) + (512 << 20)):
        raise OSError("Insufficient storage to atomically preserve the exact online replay")
    try:
        engine.buffer.save(temp_raw, identity=identity)
        if split and shutil.disk_usage(output).free < 1.02 * temp_raw.stat().st_size + (1024 << 20):
            raise OSError("Insufficient disk for a worst-case zstd replay and learner")
        subprocess.run(["zstd", "-q", "-T2", "-3", "-f", str(temp_raw), "-o", str(temp_sidecar)], check=True)
        replay_record = dict(file=sidecar.name, sha256=hash_file(temp_sidecar), bytes=temp_sidecar.stat().st_size)
        state = dict(
            schema=1, identity=identity, reward_config=asdict(engine.task.reward_config),
            task_version=engine.task_version,
            engine=cpu_tree(engine.state_dict()), physical=capture_physical_checkpoint(engine.env),
            rng=get_rng(), prefill=prefill, totals=totals, replay=replay_record,
            evaluation_pending=(iteration in FORMAL_ITERATIONS if evaluation_pending is None else evaluation_pending),
            watchdog=list(watchdog), watchdog_hold=hold,
        )
        actor_record = {}
        if "actor_architecture" in identity:
            metadata = v1g_actor_metadata(identity, iteration)
            if metadata["task_fingerprint"] != identity["task_fingerprint"]:
                raise ValueError("V1-G actor export requires the training task fingerprint")
            torch.save({"metadata": metadata, "actor_state_dict": state["engine"]["modules"]["actor"]}, temp_actor)
            actor_record["actor"] = {"file": actor_bundle.name, "sha256": hash_file(temp_actor)}
        torch.save(state, temp_checkpoint)
        temp_sidecar.replace(sidecar)
        temp_checkpoint.replace(checkpoint)
        if actor_record:
            temp_actor.replace(actor_bundle)
            save_averaged_actor(output, stem, engine, metadata)
        checkpoint_hash = hash_file(checkpoint)
        write_json(pointer, dict(iteration=iteration, checkpoint=checkpoint.name, sha256=checkpoint_hash,
                                 replay=replay_record, milestone=milestone, **actor_record))
        if previous and not previous["milestone"] and previous["checkpoint"] != checkpoint.name:
            (output / previous["checkpoint"]).unlink(missing_ok=True)
            (output / previous["replay"]["file"]).unlink(missing_ok=True)
            if "actor" in previous:
                (output / previous["actor"]["file"]).unlink(missing_ok=True)
                (output / previous["checkpoint"]).with_suffix(".averaged.actor.pt").unlink(missing_ok=True)
    finally:
        temp_raw.unlink(missing_ok=True)
        temp_sidecar.unlink(missing_ok=True)
        temp_checkpoint.unlink(missing_ok=True)
        temp_actor.unlink(missing_ok=True)
    return checkpoint


def run_identity(args, engine, asset, reference):
    scene = scene_identity(engine.task, asset, reference, "d0-object-centric-hybrid")
    scene.pop("teacher_sha256")
    identity = dict(
        campaign="cube1_v1f_from_scratch_online", physical=scene, task_version=TASK_VERSION,
        reward=asdict(R0_REWARD), learner=engine.cfg.to_dict(), execution_backend=args.backend,
        model={"physical_state_dim": 134, "feature_dim": 370, "issued_command_dim": 64,
               "wrist_context_dim": 24, "physics_context_dim": 10, "prediction_dim": 92,
               "hidden": [2048, 2048, 2048], "activation": "silu", "layer_norm": True},
        fresh_initialization={"world_model": True, "actor": True, "critic": True,
                              "historical_replay": False, "teacher": None},
        reset={"first_frame_fraction": .25, "uniform_rsi_fraction": .5, "adaptive_rsi_fraction": .25},
    )
    if engine.actor.observation_dim != OBSERVATION_DIM:
        identity["actor_observation_dim"] = engine.actor.observation_dim
    if args.initialize_from is not None:
        identity["fresh_initialization"].update(world_model=False, actor=False)
    return identity


def formal_schedule(max_iterations, evaluation_interval):
    if evaluation_interval is None:
        return tuple(step for step in FORMAL_ITERATIONS if step <= max_iterations)
    return (*range(evaluation_interval, max_iterations, evaluation_interval), max_iterations)


def version():
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    git_status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True)
    return {"git_commit": result.stdout.strip(), "git_status": git_status.stdout.splitlines(),
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(), "physical_dtype": "float32",
            # Every switch as this process sees it: several of them (finger room, loaded contact, arm speed cost, ...) appear nowhere else in the record.
            "switches": {name: value for name, value in sorted(os.environ.items()) if name.startswith("DEXGYM_")}}


def gpu_utilization():
    try:
        raw = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits",
             "-i", str(torch.cuda.current_device())], text=True, capture_output=True, check=True, timeout=3,
        )
        return int(raw.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def append_log(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def repair_log(path, checkpoint_iteration):
    if not path.exists():
        return {}
    temporary = path.with_name("." + path.name + ".restore")
    discarded = []
    with path.open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as target:
        for line in source:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record["iteration"] <= checkpoint_iteration:
                target.write(line)
            else:
                discarded.append(line)
    if discarded:
        with path.with_name("reworked_metrics.jsonl").open("a", encoding="utf-8") as history:
            history.writelines(discarded)
    temporary.replace(path)
    rolled_back = [json.loads(line) for line in discarded]
    return dict(
        iterations=len(rolled_back),
        attempted_physical_intervals=sum(row["physical"]["physical_full_intervals"]
                                         + row["physical"]["partial_interval"] for row in rolled_back),
        physical_solver_substeps=sum(row["physical"]["physical_solver_substeps"] for row in rolled_back),
        wm_optimizer_updates=sum(row["world_model"].get("optimizer_updates", 5) for row in rolled_back),
        actor_updates=sum(bool(row["policy"]) for row in rolled_back),
        critic_updates=sum(20 * bool(row["policy"]) for row in rolled_back),
        elapsed_seconds=sum(row["iteration_seconds"] for row in rolled_back),
    )


def evaluate(args, engine, asset, reference, starts, checkpoint, row):
    from .evaluation_manager import evaluate_milestone

    target = args.output / "evaluations" / f"{engine.iteration:05d}"
    target.mkdir(parents=True, exist_ok=True)
    if (target / "completed.json").exists():
        return
    # Evaluation does not advance the training sampler, learner or RNG.
    rng = get_rng()
    try:
        review = evaluate_milestone(asset, reference, starts, engine, target, library=args.library)
    finally:
        restore_rng(rng)
    write_json(target / "training_metrics.json", row)
    write_json(target / "task_config.json", asdict(engine.task.physical.config))
    write_json(target / "reward_config.json", asdict(engine.task.reward_config))
    write_json(target / "completed.json", dict(iteration=engine.iteration, checkpoint=checkpoint.name,
                                               checkpoint_sha256=hash_file(checkpoint),
                                               task_version=engine.task_version, review=review))


def watch_state(recent):
    """Warn only on persistent, opposite movement in comparable collection statistics."""
    if len(recent) < recent.maxlen:
        return False
    previous, current = tuple(recent)[:len(recent)//2], tuple(recent)[len(recent)//2:]
    avg = lambda rows, k: sum(row[k] for row in rows) / len(rows)
    return (avg(current, "imagined") - avg(previous, "imagined") > .12
            and avg(previous, "physical") - avg(current, "physical") > .12
            and avg(current, "drop") - avg(previous, "drop") > .02)


def start_fresh(output, engine, identity, milestones, *, warm_start=None, **source):
    cfg = engine.cfg
    physical = engine.task.physical
    write_json(output / "manifest.json", dict(identity=identity, runtime=version(), config=asdict(physical.config),
                                               planned_formal_evaluations=milestones, task_version=engine.task_version,
                                               warm_start=warm_start, control_hz=50, physics_hz=500, initial_hashes={
                                                   name: module_hash(module) for name, module in engine.modules().items()
                                               }, **source))
    before = perf_counter()
    physical_prefill = metrics(engine.collect(cfg.warmup_steps))
    fitted = fit_prefill_normalizers(engine.wm, engine.fail_head, engine.buffer, engine.task.simulator_context,
                                     expected_steps=cfg.warmup_steps, retain_wm_statistics=warm_start is not None)
    prefill = dict(physical=physical_prefill, collected_transitions=engine.sim_steps,
                   actual_solver_substeps=int(engine.solver_substeps), normalization=fitted,
                   warm_start=warm_start, wall_seconds=perf_counter() - before)
    totals = dict(valid_physical_intervals=0, attempted_physical_intervals=0,
                  physical_solver_substeps=0, imagined_candidates=0, imagined_active_intervals=0)
    write_json(output / "prefill.json", prefill)
    print(json.dumps({"event": "prefill_complete", **prefill}), flush=True)
    return prefill, totals


def train(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    ledger = output / "training_metrics.jsonl"
    if not args.resume and any(path.exists() for path in (pointers(output), ledger)):
        raise FileExistsError("Choose a fresh experiment directory or explicitly resume")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    cfg = config(args.smoke, args.seed)
    asset, model, reference, starts = open_scene(args)
    termination = (TerminationConfig() if args.hand_object_penetration_mm is None else
                   HandObjectTerminationConfig(hand_object_penetration_m=.001 * args.hand_object_penetration_mm))
    physical = make_physical_env(model, reference, starts, num_envs=16 if args.smoke else 4096,
                                 device=device, seed=args.seed, termination_config=termination)
    sampler = enable_full_reference(physical, adaptive=True)
    wm = OnlineDynamics(model, device)
    replay = OnlineReplay(cfg.buffer_steps, physical.num_envs, device, seed=args.seed + 71)
    actor_dim = OBSERVATION_DIM_WITHOUT_SURFACE if args.omit_surface_geometry else OBSERVATION_DIM
    engine = OnlineCubeEngine(physical, cfg, output, world_model=wm, replay=replay, backend=args.backend,
                              actor_observation_dim=actor_dim)
    identity = run_identity(args, engine, asset, reference)
    watchdog = deque(maxlen=200)
    hold = None
    if args.resume:
        payload, replay = load_checkpoint(output, args.resume, identity, device)
        identity["fresh_initialization"] = payload["identity"]["fresh_initialization"]
        migrated = payload["identity"].get("actor_observation_dim", OBSERVATION_DIM) != actor_dim
        if migrated and args.reward_revision:
            raise ValueError("Start the observation and reward revisions from separate checkpoints")
        engine.buffer = replay
        engine.task.set_reward_config(RewardConfig(**payload["reward_config"]))
        restore_physical_checkpoint(engine.env, payload["physical"])
        engine.load_state_dict(payload["engine"], migrate_actor_observation=migrated)
        restore_rng(payload["rng"])
        prefill, totals = payload["prefill"], payload["totals"]
        watchdog.extend(payload["watchdog"])
        hold = payload.get("watchdog_hold")
        reworked = repair_log(ledger, engine.iteration)
        append_log(output / "resume_events.jsonl", dict(iteration=engine.iteration, version=version(),
                    origin=str(args.resume), counts=totals, reused_training_cost=reworked,
                    actor_observation_dim=actor_dim, migrated_actor_observation=migrated))
        if migrated:
            engine.task_version = f"{engine.task_version}-O1"
            watchdog.clear()
            write_json(output / "manifest.json", dict(identity=identity, runtime=version(),
                       config=asdict(physical.config), library=str(args.library),
                       planned_formal_evaluations=FORMAL_ITERATIONS, control_hz=50, physics_hz=500,
                       task_version=engine.task_version, observation_revision=dict(
                           iteration=engine.iteration, source_checkpoint=str(Path(args.resume).resolve()),
                           source_sha256=hash_file(Path(args.resume)), removed_group="surface_geometry",
                           source_observation_dim=OBSERVATION_DIM, actor_observation_dim=actor_dim,
                           critic_observation_dim=engine.task.context_dim)))
            print(json.dumps(dict(event="actor_observation_migrated", iteration=engine.iteration,
                                  actor_observation_dim=actor_dim)), flush=True)
        elif args.reward_revision:
            proposal = json.loads(args.reward_revision.read_text(encoding="utf-8"))
            revision = prepare_reward_revision(engine, proposal, args.resume, formal_iterations=FORMAL_ITERATIONS)
            folder = output / "task_revisions"
            folder.mkdir(exist_ok=True)
            write_json(folder / f"{engine.iteration:05d}.json", revision.audit)
            apply_reward_revision(engine, revision)
            watchdog.clear()
            hold = None
        elif payload["evaluation_pending"] and not args.smoke:
            file = output / f"checkpoint_{engine.iteration:05d}.pt"
            evaluate(args, engine, asset, reference, starts, file, totals["last"])
    else:
        if args.omit_surface_geometry:
            engine.task_version = f"{TASK_VERSION}-O1"
        if termination.hand_object_penetration_m is not None:
            engine.task_version += "-T1"
        warm_start = (None if args.initialize_from is None else
                      initialize_from_checkpoint(engine, args.initialize_from, identity))
        prefill, totals = start_fresh(output, engine, identity, FORMAL_ITERATIONS,
                                      warm_start=warm_start, library=str(args.library))

    run_iterations(args, engine, asset, reference, starts, identity, prefill, totals, watchdog, hold, sampler,
                   FORMAL_ITERATIONS, evaluate=evaluate)


def run_iterations(args, engine, asset, reference, starts, identity, prefill, totals, watchdog, hold, sampler,
                   milestones, *, evaluate, after_checkpoint=None):
    cfg = engine.cfg
    output = args.output
    ledger = output / "training_metrics.jsonl"
    latest_gpu = None
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    max_iteration = min(args.stop_after or cfg.max_iterations, cfg.max_iterations)
    if engine.iteration >= max_iteration:
        return
    next_recovery = monotonic() + args.recovery_seconds
    next_telemetry = 0.
    prior_probe = (output / "warmup_probe.json").exists()
    frozen_for_study = getattr(args, "study_wm_only", False)
    asynchronous = bool(getattr(args, "async_evaluation", False)) and hasattr(evaluate, "launch")
    wm_breakdown = WorldModelBreakdown() if os.environ.get("DEXGYM_WM_BREAKDOWN") == "1" else None
    fit_world_model = (engine.fit_world_model if wm_breakdown is None else
                       partial(engine.fit_world_model, timing=wm_breakdown))
    pending = None
    if frozen_for_study:
        engine.freeze_policy_normalizers = True
    from .stages import apply_stage, load_stages, refresh_replay_priority

    stages = load_stages()
    from ..capture_memory import arena_used
    from .competence import attach

    competence = attach(engine.task.physical, engine)
    for at in sorted(stages):
        if at <= engine.iteration:  # a resumed run re-applies stages it already passed
            apply_stage(engine, stages[at])
    for step in range(engine.iteration + 1, max_iteration + 1):
        t0 = perf_counter()
        engine.iteration = step
        if step % 16 == 0 and getattr(engine.buffer, "phase_weights", None) is not None:
            refresh_replay_priority(engine)
        if step in stages:
            applied = apply_stage(engine, stages[step])
            print(json.dumps(dict(event="stage", iteration=step, applied=applied)), flush=True)
            append_log(ledger, dict(event="stage", iteration=step, applied=applied))
        if getattr(engine.buffer, "gravity_ramp", None) is not None:
            engine.set_study_gravity(step)
        relaxation = getattr(engine.task.physical, "orientation_relaxation", None)
        if hasattr(relaxation, "set_iteration"):
            relaxation.set_iteration(step)
        if getattr(engine.buffer, "assisted", False):
            from ..round3_assistance import scale

            engine.task.physical.assistance_scale.fill_(scale(step))
        collected = metrics(engine.collect(round(1 / cfg.utd)))
        t_collect = perf_counter()
        if wm_breakdown is not None:
            wm_breakdown.reset()
        wm_metrics = metrics(average([fit_world_model() for _ in range(getattr(engine, "wm_batches_override", None) or cfg.wm_batches)]))
        t_wm = perf_counter()
        if wm_breakdown is not None:
            wm_breakdown_wall_unix_s = time()
        if (step > max(cfg.wm_only_iters, _WM_ONLY_UNTIL) and not args.smoke and not frozen_for_study
                and (hold or watch_state(watchdog))):
            from .evaluation_manager import matched_watchdog

            if hold is None:
                hold = {"iteration": step, "checks": 0}
                watchdog.clear()
            if (step - hold["iteration"]) % WATCHDOG_REFRESH == 0:
                check = matched_watchdog(asset, reference, starts, engine)
                hold["checks"] += 1
                append_log(output / "watchdog.jsonl", dict(iteration=step, event="matched_physical_probe", **check))
                if check["compatible"]:
                    hold = None
        if step > cfg.wm_only_iters and hold is None and not frozen_for_study and step > _WM_ONLY_UNTIL:
            policy_metrics = metrics(engine.policy_update())
        else:
            policy_metrics = {}
        t_update = perf_counter()
        if collected["solver_overflow"] or collected["numerical_failure"] or collected["partial_interval"]:
            append_log(output / "physics_failures.jsonl", dict(iteration=step, **collected))
        if policy_metrics:
            watchdog.append(dict(imagined=policy_metrics["imagined_return"] / cfg.horizon,
                                 physical=collected["reward"], drop=collected["drop_rate"]))
        totals["valid_physical_intervals"] += collected["physical_valid_transitions"]
        totals["attempted_physical_intervals"] = engine.sim_steps - prefill["collected_transitions"]
        totals["physical_solver_substeps"] = int(engine.solver_substeps) - prefill["actual_solver_substeps"]
        totals["imagined_candidates"] += policy_metrics.get("imagined_transitions", 0)
        totals["imagined_active_intervals"] += policy_metrics.get("imag_active_intervals", 0)
        if monotonic() >= next_telemetry:
            latest_gpu = gpu_utilization()
            next_telemetry = monotonic() + 30.
        free, total = torch.cuda.mem_get_info()
        elapsed = t_update - t0
        row = dict(iteration=step, task_version=engine.task_version, physical=collected, world_model=wm_metrics,
                   policy=policy_metrics, counts={key: value for key, value in totals.items() if key != "last"},
                   actor_paused_for_model_repair=hold is not None or frozen_for_study,
                   world_model_updates=engine.wm_updates, actor_updates=engine.policy_updates,
                   critic_updates=engine.critic_updates, collection_seconds=t_collect - t0,
                   wm_seconds=t_wm - t_collect, iteration_seconds=elapsed,
                   attempted_intervals_per_second=engine.env.num_envs * round(1/cfg.utd) / elapsed,
                   gpu=dict(used_bytes=total - free, peak_torch_bytes=torch.cuda.max_memory_allocated(),
                            capture_arena_used_bytes=arena_used(engine.device), utilization_percent_sampled=latest_gpu),
                   wall_seconds=engine.wall_offset + perf_counter() - engine.started_at,
                   replay=engine.buffer.counts())
        perception = getattr(engine.task.physical, "perception", None)
        if perception is not None:
            from ..perception import _ARM_SCALE

            # Curriculum levels for new episodes, and the arm scale the running episodes actually carry.
            if competence is not None:
                row["competence"] = competence.metrics()
            row["sim2real"] = dict(perception_scale=float(torch.as_tensor(perception.scale).float().mean()),
                                   arm_scale=float(torch.as_tensor(perception.arm_scale).float().mean()),
                                   episode_arm_scale_mean=float(
                                       engine.task.physical.perception_state[:, _ARM_SCALE].mean()))
            row["sim2real"]["applied"] = applied_disturbances(engine.task.physical)
        if wm_breakdown is not None:
            row["wm_breakdown"] = wm_breakdown.metrics(t_wm - t_collect)
            row["wm_breakdown_wall_unix_s"] = wm_breakdown_wall_unix_s
        if getattr(engine.buffer, "gravity_ramp", None) is not None:
            row["training_gravity_g"] = engine.study_gravity_scale
        if hasattr(relaxation, "limits"):
            row["orientation_relaxation_degrees"], row["orientation_relaxation_persistence"] = relaxation.limits()
        totals["last"] = row
        append_log(ledger, row)
        if step == cfg.wm_only_iters and not prior_probe:
            if engine.policy_updates or engine.critic_updates:
                raise RuntimeError("Optimizer updates occurred during the frozen WM-only phase")
            # This uses the actual graph-friendly H16 task with physical replay starts.
            probe = metrics(engine.probe_policy_gradients())
            write_json(output / "warmup_probe.json", dict(iteration=step, probe=probe,
                       wm_updates=engine.wm_updates, actor_updates=engine.policy_updates,
                       critic_updates=engine.critic_updates, reset=sampler.metrics()))
        formal = not args.smoke and step in milestones
        milestone = formal or step == cfg.wm_only_iters
        repair_exhausted = hold is not None and step - hold["iteration"] >= WATCHDOG_REPAIR_LIMIT
        if pending is not None and evaluate.done(pending):
            # The measured guard applies as soon as the background evaluation completes.
            finished, pending = pending, None
            if evaluate.finish(finished) is True:
                return
        required = milestone or stopping or repair_exhausted or step == max_iteration
        if required or (pending is None and monotonic() >= next_recovery):
            if pending is not None:
                # Save no later package while an earlier milestone is still being measured.
                finished, pending = pending, None
                if evaluate.finish(finished) is True:
                    return
            checkpoint = save_checkpoint(output, engine, identity, prefill, totals, watchdog, hold,
                                         milestone=milestone, evaluation_pending=formal)
            print(json.dumps(dict(event="checkpoint", iteration=step, path=str(checkpoint))), flush=True)
            next_recovery = monotonic() + args.recovery_seconds
            if formal and asynchronous:
                pending = evaluate.launch(args, engine, asset, reference, starts, checkpoint, row)
                if stopping or step == max_iteration:
                    finished, pending = pending, None
                    if evaluate.finish(finished) is True:
                        return
            elif formal and evaluate(args, engine, asset, reference, starts, checkpoint, row) is True:
                return
            if after_checkpoint is not None and pending is None:
                after_checkpoint()
        if step == 1 or step % 25 == 0 or step == max_iteration:
            print(json.dumps({"event": "progress", **row}), flush=True)
        if args.smoke and step > cfg.wm_only_iters:
            if policy_metrics["actor_parameter_change"] <= 0 or policy_metrics["action_gradient_nonzero_fraction"] <= 0:
                raise RuntimeError("The from-scratch H16 update did not move the actor")
        if stopping:
            return
        if repair_exhausted:
            raise RuntimeError("Model exploitation watchdog did not recover under the fixed-H16 repair budget")


def main():
    os.environ.setdefault("MUJOCO_GL", "egl")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--library", type=Path, default=LIBRARY)
    args.add_argument("--output", type=Path, required=True)
    args.add_argument("--backend", choices=("eager", "cuda_graph"), default="cuda_graph")
    args.add_argument("--seed", type=int, default=49)
    args.add_argument("--resume", nargs="?", const="latest")
    args.add_argument("--initialize-from", type=Path, help="Initialize actor and D0 for a task revision with fresh replay")
    args.add_argument("--reward-revision", type=Path, help="Registered reward proposal for a restored formal checkpoint")
    args.add_argument("--omit-surface-geometry", action="store_true",
                      help="Use 745D actor input, or migrate an explicit 757D checkpoint into a fresh run")
    args.add_argument("--hand-object-penetration-mm", type=float,
                      help="Terminate on a hand-object depth above this limit in any physical substep")
    args.add_argument("--smoke", action="store_true")
    args.add_argument("--stop-after", type=int)
    args.add_argument("--recovery-seconds", type=float, default=900.)
    parsed = args.parse_args()
    if parsed.resume and parsed.initialize_from is not None:
        args.error("Choose checkpoint resume or warm-start initialization")
    if parsed.reward_revision and (not parsed.resume or parsed.resume == "latest" or parsed.smoke):
        args.error("--reward-revision requires an explicit evaluated formal checkpoint path")
    train(parsed)


if __name__ == "__main__":
    main()
