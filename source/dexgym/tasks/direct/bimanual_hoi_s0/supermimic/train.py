"""Train and qualify the Cube1 model-based baseline with the shared Engine."""

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import subprocess
import time

import numpy as np
import torch

from dexgym.algorithms.supermimic.dex_reference.engine import SuperMimicEngine
from dexgym.algorithms.supermimic.dex_reference.execution import WorldModelGradientGraph

from ..assets import load_object_asset
from ..assets.build_assets import SOURCE_XML, _assemble
from ..cube1_formal import reward_settings
from ..cube1_reward_ab import shared_starts
from ..physics.contract import SUBSTEPS
from ..reference.cube1 import load_cube1_reference
from .codec import HybridStateCodec, HybridStructuredStateCodec, StructuredStateCodec
from .config import (
    PPO6000_SHA256, PPO6000_TRANSITIONS, R0_REWARD, load_teacher, make_learner_config, make_physical_env,
)
from .diagnostics import compare_imagined_return, verify_reward_reuse, watchdog_allows, wrist_parity_report
from .evaluate import evaluate_actor, write_json
from .exploration import StructuredExplorer, coverage_report
from .replay import CubeReplay, PhysicalReplayEnv
from .task_adapter import CubeTask


LIBRARY = Path("data/hoi/processed/cube1_1085186d_000165_000543")
TEACHER = Path("models/bimanual_hoi_s0/cube1_v1d_seed49_update_006000.pt")
BASELINE = Path("docs/bimanual_hoi_s0/v1d/evidence/cube1_formal_seed49_06000/evaluation/update_06000")
WM_CODECS = {"hybrid": HybridStateCodec, "structured": StructuredStateCodec,
             "hybrid-structured": HybridStructuredStateCodec}


def file_hash(path):
    with Path(path).open("rb") as src:
        from hashlib import file_digest
        return file_digest(src, "sha256").hexdigest()


def log_event(output, phase, **values):
    def scalar(value):
        return float(value) if isinstance(value, torch.Tensor) else value

    row = dict(phase=phase, **{name: scalar(value) for name, value in values.items()})
    line = json.dumps(row, allow_nan=False)
    with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def train_world_model(engine, output, accounting, batches, *, phase):
    start = engine.profile_time()
    tally = 0
    stats = {}
    for _ in range(batches):
        stats = engine.fit_world_model()
        tally += int(stats["wm_state_positions"])
    seconds = engine.profile_time() - start
    accounting["wm_seconds"] += seconds
    accounting["wm_training_samples"] += tally
    accounting["wm_batches"] += batches
    log_event(output, phase, update=accounting["wm_batches"], distinct_physics=engine.sim_steps,
              training_samples=accounting["wm_training_samples"], batch_seconds=seconds, **stats)


def collect(engine, output, accounting, steps, *, key):
    start = engine.profile_time()
    previous = engine.sim_steps
    stats = engine.collect(steps)
    seconds = engine.profile_time() - start
    transitions = engine.sim_steps - previous
    new_rows = engine.buffer.chronological()[-steps:]
    substeps = int(engine.buffer.data["physical_substeps"][new_rows].sum())
    accounting[key] += transitions
    accounting["physical_solver_substeps"] += substeps
    accounting["collection_seconds"] += seconds
    log_event(output, "physical_collection", cumulative_transitions=engine.sim_steps, phase_transitions=transitions,
              physical_solver_substeps=substeps, phase_seconds=seconds, **stats)


def module_hash(module):
    digest = sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def parameter_snapshot(module):
    return [value.detach().clone() for value in module.parameters()]


def parameter_change(module, before):
    return max(float((value.detach() - old).abs().max())
               for value, old in zip(module.parameters(), before, strict=True))


def advance_policy(engine, output, accounting, updates):
    actor_before = parameter_snapshot(engine.actor)
    critic_before = parameter_snapshot(engine.critic)
    wm_before = module_hash(engine.wm)
    for _ in range(updates):
        engine.iteration += 1
        stats = engine.policy_update()
        accounting["actor_updates"] += 1
        accounting["imagined_transitions"] += engine.cfg.horizon * engine.cfg.pi_batch
        accounting["actor_seconds"] += stats.pop("actor_seconds")
        accounting["critic_seconds"] += stats.pop("critic_seconds")
        log_event(output, "actor_critic", iteration=engine.iteration, **stats,
                  actor_gradient=engine.last_gradients.get("actor", 0.),
                  critic_gradient=engine.last_gradients.get("critic", 0.))
    change = dict(actor_maximum_parameter_change=parameter_change(engine.actor, actor_before),
                  critic_maximum_parameter_change=parameter_change(engine.critic, critic_before),
                  wm_frozen_during_actor_updates=module_hash(engine.wm) == wm_before)
    if not change["actor_maximum_parameter_change"] or not change["critic_maximum_parameter_change"]:
        raise RuntimeError("No actual actor or critic parameter update")
    if not change["wm_frozen_during_actor_updates"]:
        raise RuntimeError("World model changed during frozen-weight actor updates")
    return change


def rank(report):
    full = report["full"]
    obtained = full.get("observed_time_metrics") or {}
    obj = obtained.get("object", {})
    position = obj.get("position_mm", {}).get("rms")
    rotation = obj.get("rotation_deg", {}).get("rms")
    return (full["qualified_full_motion"], full["observed_control_intervals"],
            report["windows"]["150"]["precision_pass"] + report["windows"]["50"]["precision_pass"],
            -(position if position is not None else 1e9), -(rotation if rotation is not None else 1e9))


def evaluate(engine, asset, ref, starts, output, accounting, *, diagnostics, baseline_dir, actor=None):
    start = engine.profile_time()
    report = evaluate_actor(asset, ref, starts, engine.actor if actor is None else actor, engine.task.reward_config,
                            output, diagnostics=diagnostics, baseline_dir=baseline_dir)
    accounting["native_evaluation_seconds"] += engine.profile_time() - start
    accounting["native_evaluation_control_intervals"] += report["full"]["observed_control_intervals"]
    accounting["native_evaluation_control_intervals"] += sum(
        case["observed_control_intervals"] for group in report["windows"].values() for case in group["cases"]
    )
    accounting["native_evaluation_control_intervals"] += sum(
        case["observed_control_intervals"] for case in report.get("perturbations", {}).get("cases", {}).values()
    ) + sum(case["observed_control_intervals"] for case in report.get("dependency", {}).values())
    return report


def bind_outputs(root, name, engine, identity, accounting):
    checkpoint = root / f"{name}.pt"
    engine.save(checkpoint, engine.iteration)
    sampling = root / f"{name}_sampling.pt"
    temporary = sampling.with_suffix(".tmp")
    torch.save(dict(reset_rng=engine.task.physical.rng.get_state(),
                    exploration=engine.task.explorer.state_dict()), temporary)
    temporary.replace(sampling)
    write_json(checkpoint.with_suffix(".json"), dict(
        checkpoint_sha256=file_hash(checkpoint), identity=identity,
        replay_source_identity=getattr(engine, "replay_source_identity", identity),
        learner=engine.cfg.to_dict(), reward=asdict(engine.task.reward_config),
        accounting=accounting, actor_sha256=module_hash(engine.actor), wm_sha256=module_hash(engine.wm),
        sampling_file=sampling.name, sampling_sha256=file_hash(sampling),
    ))
    return checkpoint


def restore(engine, checkpoint, replay, identity, storage):
    source = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    if source["checkpoint_sha256"] != file_hash(checkpoint) or source["identity"] != identity:
        raise ValueError("Model checkpoint does not match the frozen physical experiment")
    expected = source["learner"]
    actual = engine.cfg.to_dict()
    optimizer_fields = ("optimizer", "wm_optimizer", "actor_optimizer", "critic_optimizer")
    if (tuple(expected["wm_hidden"]) != tuple(actual["wm_hidden"])
            or any(expected.get(name) != actual.get(name) for name in optimizer_fields)):
        raise ValueError("Load the checkpoint with the original WM width and optimizer")
    sampling = checkpoint.parent / source["sampling_file"]
    if source["sampling_sha256"] != file_hash(sampling):
        raise ValueError("Checkpoint sampling state differs from its archive")
    changed_reward = source["reward"] != asdict(engine.task.reward_config)
    if changed_reward:
        critic = deepcopy(engine.critic.state_dict())
        critic_optimizers = [deepcopy(item.state_dict()) for item in engine.optimizers_for("critic")]
    engine.load(checkpoint)
    if changed_reward:
        engine.critic.load_state_dict(critic)
        for optimizer, state in zip(engine.optimizers_for("critic"), critic_optimizers, strict=True):
            optimizer.load_state_dict(state)
    engine.restored_reward_changed = changed_reward
    engine.replay_source_identity = source.get("replay_source_identity", source["identity"])
    load_physical_replay(engine, replay, identity, storage, engine.replay_source_identity)
    state = torch.load(sampling, map_location="cpu", weights_only=True)
    engine.task.physical.rng.set_state(state["reset_rng"])
    engine.task.explorer.load_state_dict(state["exploration"])
    engine.task.explorer.episode.fill_(-1)
    engine.obs = engine.env.reset()[0]["policy"]
    return source["accounting"]


def load_physical_replay(engine, path, identity, storage, source_identity):
    # Replay stores full physical states and issued commands. The codec choice
    # affects the network target, independently of the stored physical data.
    if dict(source_identity, learned_codec=identity["learned_codec"]) != identity:
        raise ValueError("Replay belongs to a different physical experiment")
    engine.buffer = CubeReplay.load(path, engine.env, identity=source_identity, storage_device=storage)


@torch.no_grad()
def normalize_physical_replay(engine):
    data = engine.buffer.data
    for physical_rows in engine.buffer.chronological().split(8):
        fields = {name: data[name][physical_rows, :engine.buffer.train_end].to(engine.device)
                  for name in ("x", "x1", "u", "aux", "torque", "valid", "full_step")}
        valid = fields["valid"].bool()
        full = valid & fields["full_step"].bool()
        sim = engine.task.simulator_context[:engine.buffer.train_end].expand(len(physical_rows), -1, -1)
        x, u = fields["x"][valid], fields["u"][valid]
        engine.wm.norm.update(engine.wm.inputs(engine.task.dynamics(x, sim[valid], fields["aux"][valid]), u))
        engine.torque_norm.update(fields["torque"][valid])
        engine.fail_head.norm.update(engine.fail_head.features(x, u))
        engine.update_delta_normalization(fields["x"][full], fields["x1"][full])


def choose_horizon(engine, output, gradient_environment, accounting, args, *, stage="initial"):
    from .qualification import gradient_report, prediction_report, qualification_report

    begin = engine.profile_time()
    prediction = prediction_report(engine, split="qualification", batch=args.qualification_batch,
                                   seed=args.seed + 7301, evidence_path=output / f"{stage}_predictions.pt")
    gradients = gradient_report(engine, gradient_environment, seed=args.seed + 7302,
                                evidence_path=output / f"{stage}_gradients.pt")
    verdict = qualification_report(prediction, gradients)
    accounting["qualification_seconds"] += engine.profile_time() - begin
    accounting["qualification_physical_transitions"] += gradients["physical_transitions"]
    accounting["qualification_physical_solver_substeps"] += gradients["physical_solver_substeps"]
    write_json(output / f"{stage}_qualification.json", verdict)
    return verdict


def run(args):
    if args.num_envs < 3 or args.physical_budget < 0 or args.physical_budget > 2_000_000:
        raise ValueError("Initial budget must fit the registered maximum and have lanes for three splits")
    if not 0 <= args.online_budget <= 10_000_000 or args.wm_iterations < 0 or args.actor_updates < 1:
        raise ValueError("Invalid training budget")
    if (args.resume or args.replay_source_manifest) and not args.replay:
        raise ValueError("Provide the saved replay")
    if args.replay and not (args.resume or args.replay_source_manifest):
        raise ValueError("Provide the replay's original physical manifest when starting a new model")
    if args.replay_source_manifest and args.physical_budget:
        raise ValueError("Use --physical-budget 0 for a replay-only world model comparison")
    if bool(args.paired_fit_batches) != bool(args.exclude_probe_frames) or args.paired_fit_batches < 0:
        raise ValueError("Paired fitting needs the protected evaluation frame registry")
    if not args.resume and ((not args.replay and args.physical_budget < args.num_envs * 8) or args.wm_iterations < 1):
        raise ValueError("A fresh run requires physical data and active multistep WM training")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    started = time.perf_counter()
    asset = load_object_asset("cube1")
    model = asset.load_model()
    reference, reference_audit = load_cube1_reference(args.library, model)
    starts = shared_starts(args.qualification or args.library / "rsi_qualification.json", reference)
    reward = R0_REWARD if args.reward_config is None else reward_settings(
        asdict(R0_REWARD) | json.loads(args.reward_config.read_text(encoding="utf-8")))
    teacher, _ = load_teacher(args.teacher, reference, args.device)
    physical = make_physical_env(model, reference, starts, num_envs=args.num_envs,
                                 device=args.device, seed=args.seed, reward_config=reward)
    wrapped = PhysicalReplayEnv(physical)
    collect_steps = args.physical_budget // args.num_envs
    storage = torch.device(args.replay_device or args.device)

    def make_replay(capacity):
        return CubeReplay(capacity, wrapped, reserve_steps=collect_steps, storage_device=storage)

    task = CubeTask(physical, engine_env=wrapped, teacher=teacher, replay_factory=make_replay)
    if args.codec in WM_CODECS:
        task.codec = WM_CODECS[args.codec](task.codec.geometry)
    explorer = StructuredExplorer(args.num_envs, args.device, seed=args.seed + 100)
    task.explorer = explorer

    def collection_action(raw, _memory):
        action = explorer(raw, wrapped.episode_id)
        wrapped.behavior_id = explorer.behavior_id
        return action

    task.collection_action = collection_action
    cfg = make_learner_config(
        seed=args.seed, max_iterations=max(1, args.wm_iterations), wm_only_iters=0,
        wm_batch=args.wm_batch, wm_window=args.wm_window, wm_batches=args.wm_batches, wm_hidden=(args.wm_width,) * 3,
        buffer_steps=collect_steps + 256, pi_batch=args.actor_batch, imagination_start_reserve=8,
        kinematic_loss_weight=args.kinematic_loss_weight,
        wm_optimizer=args.wm_optimizer, actor_optimizer=args.actor_optimizer,
        critic_optimizer=args.critic_optimizer, critic_lr=args.critic_lr, policy_ema_decay=args.policy_ema,
    )
    engine = SuperMimicEngine(task, cfg, args.output)
    engine.masked_normalization = args.masked_normalization
    if args.execution_backend == "cuda_graph":
        engine.wm_gradient_graph = WorldModelGradientGraph(engine)
    scene, meshes = _assemble(ground=False)
    identity = dict(reference_sha256=reference.sha256, teacher_sha256=PPO6000_SHA256,
                    scene_sha256=sha256(scene.encode()).hexdigest(),
                    mesh_sha256={name: sha256(value).hexdigest() for name, value in sorted(meshes.items())},
                    hand_scene_sha256=file_hash(SOURCE_XML), cube_asset_metadata_sha256=file_hash(asset.metadata_path),
                    num_envs=args.num_envs, dynamics="cube1-v1e-issued-command-168d", learned_codec=args.codec,
                    physics_context=task.simulator_context[0].tolist(), control_substeps=SUBSTEPS,
                    action=asdict(physical.config.action), termination=asdict(physical.config.termination),
                    training_gravity=physical.config.gravity,
                    physical_horizon=physical.config.horizon, replay_schema=1)
    provenance = dict(identity=identity, reference=reference_audit, reward=asdict(reward),
                      engine=cfg.to_dict(), seed=args.seed, teacher_physical_transitions=PPO6000_TRANSITIONS,
                      execution=dict(backend=args.execution_backend,
                                     masked_normalization=args.masked_normalization,
                                     graph_scope="wm and failure gradients" if args.execution_backend == "cuda_graph"
                                                 else "none"),
                      code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      source_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], text=True)),
                      runtime=dict(platform=platform.platform(), python=platform.python_version(),
                                   torch=torch.__version__, torch_cuda=torch.version.cuda,
                                   gpu=torch.cuda.get_device_name(physical.device) if physical.device.type == "cuda"
                                       else None),
                      initial_requested_transitions=args.physical_budget, online_requested_transitions=args.online_budget)
    write_json(args.output / "manifest.json", provenance)
    accounting = dict(
        initial_physical_transitions=0, online_physical_transitions=0, physical_solver_substeps=0,
        wm_training_samples=0, wm_batches=0, imagined_transitions=0, actor_updates=0,
        native_evaluation_control_intervals=0, collection_seconds=0., wm_seconds=0.,
        actor_seconds=0., critic_seconds=0., qualification_seconds=0., native_evaluation_seconds=0.,
        watchdog_seconds=0., watchdog_physical_transitions=0, watchdog_physical_solver_substeps=0,
        qualification_physical_transitions=0, qualification_physical_solver_substeps=0,
    )
    if args.resume:
        prior = restore(engine, args.resume, args.replay, identity, storage)
        accounting.update(prior)
        provenance["restored_checkpoint_sha256"] = file_hash(args.resume)
        provenance["critic_reset_for_new_reward"] = engine.restored_reward_changed
        write_json(args.output / "manifest.json", provenance)
    elif args.replay_source_manifest:
        replay_source = json.loads(args.replay_source_manifest.read_text(encoding="utf-8"))["identity"]
        engine.replay_source_identity = replay_source
        load_physical_replay(engine, args.replay, identity, storage, replay_source)
        chronology = engine.buffer.chronological()
        accounting["source_replay_physical_transitions"] = int(
            (engine.buffer.data["physical_substeps"][chronology] > 0).sum()
        )
        normalization_start = engine.profile_time()
        normalize_physical_replay(engine)
        accounting["replay_normalization_seconds"] = engine.profile_time() - normalization_start
        provenance["replay_source_manifest_sha256"] = file_hash(args.replay_source_manifest)
        provenance["replay_source_identity"] = replay_source
        write_json(args.output / "manifest.json", provenance)
    if torch.device(args.device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(torch.device(args.device))

    output = args.output
    initial_actor = module_hash(engine.actor)
    frozen_wm_before = module_hash(engine.wm)
    for begin in range(0, collect_steps, 32):
        collect(engine, output, accounting, min(32, collect_steps - begin), key="initial_physical_transitions")
    coverage = coverage_report(engine.buffer)
    write_json(output / "coverage_initial.json", coverage)
    parity = wrist_parity_report(engine, min(2048, args.qualification_batch * 2))
    write_json(output / "warp_wrist_parity.json", parity)
    if args.codec.startswith("hybrid") and not parity["switched"]:
        raise RuntimeError("Analytic wrist parity failed under executed Warp commands. The complete codec is required.")
    # Save the measured dataset before the longest fit. Reward-only campaigns
    # can restore it without consuming more physical transitions.
    replay_path = output / "initial_replay.pt"
    if args.save_replay and not args.replay:
        engine.buffer.save(replay_path, identity=identity)
    for _ in range(args.wm_iterations):
        train_world_model(engine, output, accounting, args.wm_batches, phase="wm_initial")
    if args.paired_fit_batches:
        from .paired_dynamics import collect_pairs, fit_pairs

        protected = json.loads(args.exclude_probe_frames.read_text(encoding="utf-8"))["gradient"]["start_frames"]
        pair_physics = make_physical_env(asset.load_model(), reference, starts, num_envs=args.gradient_worlds,
                                        device=args.device, seed=args.seed + 401, reward_config=reward)
        mark = engine.profile_time()
        batch, pair_report = collect_pairs(engine, pair_physics, excluded_frames=protected,
                                           anchors=args.paired_anchors, seed=args.seed + 801)
        pair_report["collection_seconds"] = engine.profile_time() - mark
        pair_report.update(fit_pairs(engine, batch, batches=args.paired_fit_batches, batch_size=128, weight=.30,
                                     rotation_weight=args.paired_rotation_weight,
                                     angular_response_weight=args.paired_angular_response_weight,
                                     replay_period=args.paired_replay_period,
                                     horizon_weights=args.paired_horizon_weights))
        accounting["paired_physical_transitions"] = accounting.get("paired_physical_transitions", 0) + (
            pair_report["training_physical_transitions"]
        )
        accounting["physical_solver_substeps"] += pair_report["physical_solver_substeps"]
        accounting["collection_seconds"] += pair_report["collection_seconds"]
        accounting["wm_seconds"] += pair_report["paired_fit_seconds"]
        accounting["wm_training_samples"] += pair_report["interleaved_replay_samples"]
        accounting["wm_batches"] += pair_report["interleaved_replay_updates"]
        accounting["paired_supervised_samples"] = accounting.get("paired_supervised_samples", 0) + (
            pair_report["paired_fit_samples"]
        )
        write_json(output / "paired_training.json", pair_report)
        del batch, pair_physics
    if module_hash(engine.actor) != initial_actor:
        raise RuntimeError("The Actor changed during the WM-only phase")
    if args.wm_iterations and module_hash(engine.wm) == frozen_wm_before:
        raise RuntimeError("The WM did not update its parameters")
    checkpoint = bind_outputs(output, "model_wm", engine, identity, accounting)
    reuse = verify_reward_reuse(engine, checkpoint, asset, reference, starts)
    write_json(output / "reward_reuse.json", reuse)

    from .qualification import prediction_report
    development = prediction_report(engine, split="development", batch=args.qualification_batch,
                                    seed=args.seed + 9001)
    write_json(output / "development_prediction.json", development)

    before = evaluate(engine, asset, reference, starts, output / "warm_start", accounting,
                      diagnostics=False, baseline_dir=args.baseline_dir)
    report = dict(scope="warm-start from PPO6000 on the same Cube1 trajectory",
                  warm_start_exact_actor_sha256=initial_actor, warm_start=before, reward_reuse=reuse,
                  actor_started=False, training_progress=[], selected_policy="warm_start")
    write_json(output / "campaign_status.json", dict(phase="qualifying", actor_started=False))
    gradient_env = make_physical_env(asset.load_model(), reference, starts, num_envs=args.gradient_worlds,
                                     device=args.device, seed=args.seed + 201, reward_config=reward)
    gate = choose_horizon(engine, output, gradient_env, accounting, args)
    report["qualification"] = gate
    horizon = gate["qualified_horizon"]
    if horizon is not None and args.online_budget >= args.num_envs:
        engine.cfg = replace(engine.cfg, horizon=horizon)
        for optimizer in engine.optimizers_for("actor"):
            optimizer.param_groups[0]["lr"] = engine.cfg.actor_lr
        report["selected_policy"] = "warm_start"
        best_rank = rank(before)
        checkpoint = bind_outputs(output, "model_best", engine, identity, accounting)

        def watchdog():
            began = engine.profile_time()
            scores = compare_imagined_return(engine, gradient_env)
            accounting["watchdog_seconds"] += engine.profile_time() - began
            accounting["watchdog_physical_transitions"] += scores["independent_physical_transitions"]
            accounting["watchdog_physical_solver_substeps"] += scores["independent_physical_solver_substeps"]
            return scores

        template = watchdog()
        write_json(output / "watchdog_warm_start.json", template)
        if watchdog_allows(template, template):
            task.collection_action = None
            wrapped.behavior_id.fill_(-1)
            steps_left = args.online_budget // args.num_envs
            phase_transitions = 0
            steps_per_update = round(1.0 / engine.cfg.utd)
            if not np.isclose(engine.cfg.utd * steps_per_update, 1.0):
                raise ValueError("This Cube1 campaign requires an integral number of physical control steps per update")
            for stage in (500_000, 2_000_000, 5_000_000, 10_000_000):
                remaining = min(steps_left, max(0, (stage - phase_transitions) // args.num_envs))
                updates = remaining // steps_per_update
                stop_reason = None
                if updates == 0:
                    break
                stage_dir = output / f"online_{stage:08d}"
                stage_dir.mkdir()
                bursts = []
                for begin in range(0, updates, args.actor_updates):
                    count = min(args.actor_updates, updates - begin)
                    recent = []
                    for _ in range(count):
                        # The first update uses the independently qualified model.
                        # Subsequent updates incorporate the preceding real controls.
                        recent.append(advance_policy(engine, output, accounting, 1))
                        report["actor_started"] = True
                        collect(engine, output, accounting, steps_per_update, key="online_physical_transitions")
                        train_world_model(engine, output, accounting, args.wm_batches, phase="wm_online")
                        steps_left -= steps_per_update
                        phase_transitions += steps_per_update * args.num_envs
                    had = watchdog()
                    passed = watchdog_allows(had, template)
                    bursts.append(dict(changes=recent, watchdog=had, allowed=passed))
                    if not passed:
                        stop_reason = "model_exploitation_watchdog"
                        break
                    # Development-only checks between expensive independent
                    # model/gradient requalifications at each stage boundary.
                    from .qualification import prediction_report
                    dev = prediction_report(engine, split="development", batch=min(256, args.qualification_batch),
                                            seed=args.seed + 9001)
                    if not dev["horizons"][str(horizon)]["pass"]:
                        stop_reason = "online_model_development_prediction_failed"
                        break
                after = evaluate(engine, asset, reference, starts, stage_dir / "native", accounting,
                                 diagnostics=True, baseline_dir=args.baseline_dir)
                ema_report = None
                if engine.policy_ema is not None:
                    ema_report = evaluate(engine, asset, reference, starts, stage_dir / "native_ema", accounting,
                                          diagnostics=True, baseline_dir=args.baseline_dir,
                                          actor=engine.policy_ema.actor)
                followup = choose_horizon(engine, stage_dir, gradient_env, accounting, args, stage="requalification")
                if followup["qualified_horizon"] is None or followup["qualified_horizon"] < horizon:
                    stop_reason = stop_reason or "online_world_model_lost_qualification"
                if stop_reason is None and rank(after) > best_rank:
                    best_rank = rank(after)
                    report["selected_policy"] = stage_dir.name
                    checkpoint = bind_outputs(output, "model_best", engine, identity, accounting)
                report["training_progress"].append(dict(stage_budget=stage, evidence=str(stage_dir),
                    model_gate=followup, watchdog=bursts, native_full=after["full"],
                    native_windows={name: group["precision_pass"] for name, group in after["windows"].items()},
                    ema_native_full=ema_report["full"] if ema_report else None,
                    stop_reason=stop_reason))
                bind_outputs(output, "model_latest", engine, identity, accounting)
                if stop_reason is not None or steps_left <= 0:
                    break
        else:
            report["actor_pause_reason"] = "warm_start_model_exploitation_watchdog"
    if args.save_replay and report["actor_started"]:
        engine.buffer.save(output / "online_replay.pt", identity=identity)
    report["checkpoint"] = str(checkpoint)
    wall = time.perf_counter() - started
    accounting.update(total_elapsed_seconds=wall, gpu_elapsed_hours=wall / 3600 if physical.device.type == "cuda" else 0.,
                      peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(physical.device)
                      if physical.device.type == "cuda" else 0,
                      native_evaluation_solver_substeps=accounting["native_evaluation_control_intervals"] * SUBSTEPS,
                      teacher_prior_transitions=PPO6000_TRANSITIONS,
                      replay_sample_reuse=accounting["wm_training_samples"] /
                      max(1, accounting.get("source_replay_physical_transitions", 0) +
                          accounting["initial_physical_transitions"] + accounting["online_physical_transitions"]))
    report["accounting"] = accounting
    report["status"] = "PARTIAL"
    report["reason"] = "WORLD_MODEL_QUALIFIED_POLICY_NOT_QUALIFIED" if horizon else "MODEL_BASED_PIPELINE_EXECUTED"
    if report["actor_started"] and report["selected_policy"] != "warm_start":
        report["status"] = "E4_E5_CANDIDATE"
        report["reason"] = "INDEPENDENT_REVIEW_REQUIRED"
    write_json(output / "campaign_status.json", dict(phase="finished", actor_started=report["actor_started"],
                                                     status=report["status"], reason=report["reason"]))
    write_json(output / "summary.json", report)
    return report


def parser():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--library", type=Path, default=LIBRARY)
    options.add_argument("--qualification", type=Path)
    options.add_argument("--teacher", type=Path, default=TEACHER)
    options.add_argument("--baseline-dir", type=Path, default=BASELINE)
    options.add_argument("--output", type=Path, required=True)
    options.add_argument("--resume", type=Path)
    options.add_argument("--replay", type=Path)
    options.add_argument("--replay-source-manifest", type=Path)
    options.add_argument("--reward-config", type=Path)
    options.add_argument("--device", default="cuda:0")
    options.add_argument("--replay-device")
    options.add_argument("--num-envs", type=int, default=512)
    options.add_argument("--seed", type=int, default=49)
    options.add_argument("--physical-budget", type=int, default=500000)
    options.add_argument("--online-budget", type=int, default=0)
    options.add_argument("--wm-iterations", type=int, default=300)
    options.add_argument("--wm-width", type=int, default=1280)
    options.add_argument("--wm-window", choices=(4, 8), type=int, default=8)
    options.add_argument("--wm-batch", type=int, default=768)
    options.add_argument("--wm-batches", type=int, default=3)
    options.add_argument("--kinematic-loss-weight", type=float, default=0.)
    options.add_argument("--paired-fit-batches", type=int, default=0)
    options.add_argument("--paired-anchors", type=int, default=24)
    options.add_argument("--paired-rotation-weight", type=float, default=.5)
    options.add_argument("--paired-angular-response-weight", type=float, default=0.)
    options.add_argument("--paired-replay-period", type=int, default=4)
    options.add_argument("--paired-horizon-weights", type=float, nargs=3, metavar=("H1", "H4", "H8"))
    options.add_argument("--exclude-probe-frames", type=Path)
    options.add_argument("--actor-batch", type=int, default=384)
    options.add_argument("--actor-updates", type=int, default=64,
                         help="maximum actor updates between online watchdog checks")
    options.add_argument("--qualification-batch", type=int, default=1024)
    options.add_argument("--gradient-worlds", type=int, default=128)
    options.add_argument("--codec", choices=("full", *WM_CODECS), default="full")
    options.add_argument("--execution-backend", choices=("eager", "cuda_graph"), default="eager")
    options.add_argument("--masked-normalization", action="store_true")
    for name in ("wm", "actor", "critic"):
        options.add_argument(f"--{name}-optimizer", choices=("adam", "fused-adam", "muon"))
    options.add_argument("--critic-lr", type=float)
    options.add_argument("--policy-ema", type=float)
    options.add_argument("--save-replay", action=argparse.BooleanOptionalAction, default=True)
    return options


if __name__ == "__main__":
    arguments = parser().parse_args()
    existed = arguments.output.exists()
    try:
        run(arguments)
    except Exception as failure:
        if not existed and arguments.output.is_dir():
            write_json(arguments.output / "failure.json", dict(error=type(failure).__name__, details=str(failure)))
        raise
