"""Measure control-aligned Cube1 wrench Replay and independent Oracle fixtures."""

import argparse
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import torch

from dexgym.algorithms.supermimic.dex_reference.engine import SuperMimicEngine

from ...mdp import Command
from ..codec import HybridStateCodec
from ..config import load_teacher, make_learner_config, make_physical_env
from ..contact_repair import experiment, identity, open_scene, read_json, record_run
from ..contact_sampling import collect_contact_pairs, freeze_contact_manifest
from ..evaluate import write_json
from ..exploration import PROPORTIONS, StructuredExplorer, coverage_report
from ..replay import CubeReplay, PhysicalReplayEnv
from ..task_adapter import CubeTask, ExactPPOActor
from ..train import LIBRARY, TEACHER, file_hash, module_hash
from .replay import WrenchReplayEnv, valid_reference_ranges
from .wrench_collection import SubstepWrenchCollector


HISTORICAL_TRANSITIONS = 1_402_112


def say(**values):
    import json

    print(json.dumps(values), flush=True)


def collection_engine(args, physical, teacher, *, wrapped=None, size=128):
    env = wrapped if wrapped is not None else PhysicalReplayEnv(physical)
    task = CubeTask(physical, engine_env=env, teacher=teacher,
                    replay_factory=lambda capacity: CubeReplay(capacity, env))
    task.codec = HybridStateCodec(task.codec.geometry)
    cfg = make_learner_config(seed=args.seed, wm_window=4, horizon=4, buffer_steps=size)
    return SuperMimicEngine(task, cfg, args.output / "runtime")


def freeze(args, physical):
    prior = read_json(args.prior_split)
    ranges = {name: prior["splits"][name]["reference_ranges"] for name in prior["splits"]}
    frames = set(prior.get("anchor_exclusions", {}).get("frames", ()))
    return freeze_contact_manifest(physical, args.manifest, seed=args.seed + 3000, reference_ranges=ranges,
                                   excluded_anchor_frames=sorted(frames), exclusion_source=file_hash(args.prior_split))


def _bind_context(args, physical, output):
    registration = read_json(args.manifest)
    if registration["reference_sha256"] != physical.reference.sha256:
        raise ValueError("The registered split is bound to another physical reference")
    ranges = registration["splits"][args.split]["reference_ranges"]
    # Reproducibly select only episodes starting inside the designated intervals.
    # Long episodes are truncated before any solve crosses into a held-out interval.
    physical.starts = physical.starts[valid_reference_ranges(physical.starts, ranges, reserve=12)]
    if not len(physical.starts):
        raise ValueError(f"No qualified acquisition source in {args.split}")
    write_json(output / "rollout_split.json", dict(split=args.split, ranges=ranges,
                                                   manifest_sha256=file_hash(args.manifest),
                                                   start_pool=physical.starts.tolist()))
    return ranges


def _right_contact_focus(physical, ranges, source, manifest):
    """Weight future real resets using measured right-hand loading from train Replay."""
    replay = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    receipt, sampled = replay["identity"], replay["data"]
    if (receipt.get("split") != "train" or receipt.get("split_manifest_sha256") != file_hash(manifest)
            or receipt.get("reference_sha256") != physical.reference.sha256):
        raise ValueError("The right-hand focus may only use this campaign's train Replay")
    cursor = sampled["reference_cursor"].flatten()
    valid = sampled["valid"].flatten() & sampled["wrench_valid"].all(-1).flatten()
    loaded = ((sampled["contact_mode"].long() & 2) > 0).any(-1).flatten()
    valid &= valid_reference_ranges(cursor, ranges)
    count = torch.bincount(cursor[valid], minlength=physical.num_states).float()[None, None]
    right = torch.bincount(cursor[valid & loaded], minlength=physical.num_states).float()[None, None]
    kernel = torch.ones((1, 1, 13))
    smoothed = torch.nn.functional.conv1d(right, kernel, padding=6) / (
        torch.nn.functional.conv1d(count, kernel, padding=6) + 40.)
    starts = physical.starts
    rates = smoothed.flatten()[starts.cpu()].to(starts.device)
    # Every permitted frame retains probability. Additional copies favor
    # measured right-hand support in the six neighboring control ticks.
    weight = 1 + torch.round(5 * rates).long()
    physical.starts = starts.repeat_interleave(weight)
    return dict(source_sha256=file_hash(source), valid_train_source=int(valid.sum()),
                right_loaded_train_source=int((valid & loaded).sum()), original_starts=len(starts),
                weighted_reset_pool=len(physical.starts), max_replication=int(weight.max()))


@torch.no_grad()
def continuous(args):
    args.output.mkdir(parents=True, exist_ok=False)
    asset, model, reference, starts = open_scene(args)
    teacher, _ = load_teacher(args.teacher, reference, args.device)
    physical = make_physical_env(model, reference, starts, num_envs=args.num_envs, device=args.device,
                                 seed=args.seed + args.episode_offset + {"train": 0, "development": 10000,
                                                                       "qualification": 20000}[args.split])
    if not args.manifest.exists():
        freeze(args, physical)
    ranges = _bind_context(args, physical, args.output)
    focus = (_right_contact_focus(physical, ranges, args.focus_from, args.manifest)
             if args.focus_from else None)
    wrapped = WrenchReplayEnv(physical, ranges)
    engine = collection_engine(args, physical, teacher, wrapped=wrapped, size=args.controls)
    target = torch.tensor(args.proportions, device=physical.device)
    explorer = StructuredExplorer(physical.num_envs, physical.device, seed=args.seed + args.episode_offset + 901,
                                  proportions=args.proportions)
    if focus:
        directions = explorer.templates
        left = directions[:, (*range(20), *range(40, 43), *range(46, 49))].ne(0).any(-1)
        right = directions[:, (*range(20, 40), *range(43, 46), *range(49, 52))].ne(0).any(-1)
        explorer.templates = torch.cat((directions, directions[right & ~left], directions[right]), dim=0)
        focus["pulse_template_count"] = len(explorer.templates)

    def choose(raw, _memory):
        action = explorer(raw, wrapped.episode_id)
        wrapped.behavior_id.copy_(explorer.behavior_id)
        return action

    engine.task.collection_action = choose
    deployed = identity(engine.task, asset, reference)
    deployed.update(wrench_schema=1, split=args.split, split_manifest_sha256=file_hash(args.manifest),
                    episode_namespace=args.episode_offset)
    record_run(args.output, args, deployed, historical_wm_cost=HISTORICAL_TRANSITIONS,
               wrench_schema=wrapped.wrenches.describe(), adaptive_right_focus=focus)
    started = engine.profile_time()
    measured = torch.zeros_like(target)
    for completed in range(0, args.controls, 32):
        steps = min(32, args.controls - completed)
        engine.collect(steps)
        rows = torch.arange(completed, completed + steps, device=engine.device)
        replay = engine.buffer.data
        valid = replay["valid"][rows] & ~replay["command_infeasible"][rows]
        behavior = replay["behavior_id"][rows]
        measured += torch.stack([(valid & (behavior == which)).sum() for which in range(len(target))])
        observed = measured / measured.sum().clamp_min(1.)
        weights = (target + 2. * (target - observed)).clamp_min(.02)
        weights = torch.where(target > 0., weights, 0.)
        explorer.weights.copy_(weights / weights.sum())
        if (completed + steps) % 128 == 0 or completed + steps == args.controls:
            say(phase="continuous", split=args.split, controls=(completed + steps) * args.num_envs,
                valid_by_behavior=measured.long().tolist())
    seconds = engine.profile_time() - started
    path = args.output / "wrench_replay.pt"
    engine.buffer.save(path, identity=deployed)
    replay = engine.buffer.data
    valid = replay["valid"]
    mode = replay["contact_mode"].long()
    complete = replay["wrench_valid"].all(-1) & valid
    loads_left = (mode & 1).bool()
    loads_right = (mode & 2).bool()
    coverage = coverage_report(engine.buffer)
    write_json(args.output / "collection.json", dict(
        split=args.split, attempted_controls=args.controls * args.num_envs,
        executed_controls=engine.sim_steps, physical_substeps=int(replay["physical_substeps"].sum()),
        wrench_valid_controls=int(complete.sum()), wrench_valid_substeps=int(replay["wrench_valid"].sum()),
        wrench_substep_contact_counts=[int(((mode == label) & replay["wrench_valid"]).sum()) for label in range(4)],
        mode_order=("none", "left_only", "right_only", "both"),
        contact_established_or_released_controls=int(((mode[:, :, 1:] != mode[:, :, :-1]).any(-1) & complete).sum()),
        right_loaded_controls=int((loads_right.any(-1) & complete).sum()),
        left_loaded_controls=int((loads_left.any(-1) & complete).sum()),
        valid_by_behavior=measured.long().tolist(), valid_coverage=coverage, seconds=seconds,
        replay_sha256=file_hash(path), replay_bytes=path.stat().st_size,
        adaptive_right_focus=focus,
    ))


@torch.no_grad()
def paired(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    asset, model, reference, starts = open_scene(args)
    teacher, _ = load_teacher(args.teacher, reference, args.device)
    from hashlib import sha256

    receipt = read_json(args.snapshot_receipt)
    compiled = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, compiled)
    if (receipt["reference_sha256"], receipt["teacher_sha256"], receipt["compiled_scene_sha256"], receipt["backend"]) != (
        reference.sha256, file_hash(args.teacher), sha256(compiled).hexdigest(), "cuda",
    ):
        raise ValueError("Snapshot fixture belongs to different Cube1 physics")
    physical = make_physical_env(model, reference, starts, num_envs=args.num_envs, device=args.device,
                                 seed=args.seed + args.episode_offset + 801)
    if not args.manifest.exists():
        freeze(args, physical)
    manifest = read_json(args.manifest)
    query = make_physical_env(model, reference, starts, num_envs=max(4, min(16, args.num_envs)),
                              device=args.device, seed=args.seed + 712)
    engine = collection_engine(args, query, teacher)
    if args.previous_report:
        previous = read_json(args.previous_report)
    else:
        previous = None
    wrench = SubstepWrenchCollector(physical)
    collect_contact_pairs(engine, physical, manifest, split=args.split, output=args.output, teacher=engine.actor,
                          budget=args.budget, episode_offset=args.episode_offset, extension=previous is not None,
                          previous_report=previous, substep_collector=wrench)
    record_run(args.output, args, identity(engine.task, asset, reference), diagnostic_only=False,
               snapshot_receipt_sha256=file_hash(args.snapshot_receipt),
               contact_manifest_sha256=file_hash(args.manifest), substep_wrench_schema=wrench.describe(),
               source_actor_sha256=module_hash(engine.actor))


@torch.no_grad()
def oracle_fixtures(args):
    from .oracle import evaluate_oracle, oracle_record
    from .rigid_body_dynamics import RigidBodyDynamics, RigidBodySpec

    args.output.mkdir(parents=True, exist_ok=False)
    asset, model, reference, starts = open_scene(args)
    teacher, _ = load_teacher(args.teacher, reference, args.device)
    teacher = ExactPPOActor(teacher).eval()
    physical = make_physical_env(model, reference, starts, num_envs=args.num_envs, device=args.device, seed=args.seed)
    oracle_split = "diagnostic"
    ranges = None
    if args.manifest is not None:
        if not args.manifest.exists():
            freeze(args, physical)
        ranges = _bind_context(args, physical, args.output)
        oracle_split = "independent" if args.split == "qualification" else "development"
    wrench = SubstepWrenchCollector(physical, debug_worlds=(0,)) if args.debug else SubstepWrenchCollector(physical)
    spec = RigidBodySpec.from_model(model)
    dynamics = RigidBodyDynamics(spec).to(args.device)
    device = physical.device
    count = physical.num_envs
    worlds = torch.arange(count, device=device)
    records, debug = [], []
    seconds = {}
    gravity = physical.batch.gravity().clone()
    start_frames = physical.starts[torch.linspace(0, len(physical.starts) - 1, count, device=device).long()]

    def plain_values(value):
        if isinstance(value, dict):
            return {key: plain_values(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain_values(item) for item in value]
        if isinstance(value, np.ndarray):
            return torch.as_tensor(value.copy())
        if isinstance(value, np.generic):
            return value.item()
        return value

    def capture(block, episode, tick, cursor):
        data = oracle_record(block, gravity, episode, tick)
        for name in ("object_com_world_m", "elapsed_s", "contact_mode", "physical_valid", "overflow",
                     "solver_failure", "region_wrench_world", "region_normal_load_n", "hand_direct_torque_world_nm"):
            data[name] = getattr(block, name)
        data["reference_cursor"] = cursor
        records.append({name: value.detach().to(device="cpu", copy=True) for name, value in data.items()})
        if args.debug and len(debug) < 32:
            debug.append(dict(episode_id=int(episode[0]), step_id=int(tick[0]), lanes=(0,),
                              contacts_by_substep=plain_values(block.debug_contacts)))

    # The object is moved only by an explicit isolated fixture reset. Both its
    # spin and free-fall trajectories are then produced by the original solver.
    physical.reset(frames=start_frames)
    state = physical._state
    far = state.object_pose.clone()
    far[:, 0] += .45
    far[:, 2] += .2
    spin = torch.zeros_like(state.object_twist)
    spin[1::2, 3:] = spin.new_tensor((4.0, -6.0, 9.0))
    hold = Command(state.finger_q, state.wrist_pose)
    mask = torch.ones_like(worlds, dtype=torch.bool)
    fixtures = [(True, "observed_free"), (False, "plain_free")]
    for tracing, name in fixtures:
        with physical.batch.stream():
            physical.batch.reset(mask, state.finger_q, state.finger_qd, state.wrist_pose, state.wrist_twist, far, spin)
        started = perf_counter()
        for tick in range(12):
            with physical.batch.stream():
                if tracing:
                    with wrench.capture():
                        physical.batch.step(hold)
                    capture(wrench.result(), worlds, torch.full_like(worlds, tick), torch.full_like(worlds, -1))
                else:
                    physical.batch.step(hold)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds[name] = perf_counter() - started
    first_warm = perf_counter()
    for repeat in range(args.rounds):
        frames = torch.roll(start_frames, repeat + 1) if repeat else start_frames
        obs = physical.reset(frames=frames)
        episode = worlds + (repeat + 1) * count
        tick = torch.zeros_like(worlds)
        explorer = StructuredExplorer(count, device, seed=args.seed + 129 + repeat,
                                      proportions=(.5, .25, .25, 0.))
        for _ in range(args.controls):
            cursor = physical.progress.cursor
            action = explorer(teacher(obs), episode)
            with wrench.capture():
                solved = physical.step(action, auto_reset=True)
            capture(wrench.result(), episode, tick, cursor)
            done = solved.transition.done
            boundary = torch.zeros_like(done) if ranges is None else (
                ~valid_reference_ranges(solved.transition.progress.cursor, ranges, reserve=1) & ~done
            )
            obs = physical.reset(mask=boundary) if bool(boundary.any()) else solved.observation
            done = done | boundary
            episode = episode + done.long() * (count * (args.rounds + 1))
            tick = torch.where(done, 0, tick + 1)
    seconds["contact_seconds_including_sparse_fixture_export"] = perf_counter() - first_warm
    report = evaluate_oracle(dynamics, records, split=oracle_split, selected_k=args.selected_k)
    report.update(timings=seconds, physical_control_calls=count * (24 + args.controls * args.rounds),
                  scenario_seed=args.seed, capture_semantics=wrench.describe(), compiled_physics=spec.audit(),
                  object_geom_ids=sorted(physical.batch.layout.object_geom_ids),
                  split_manifest_sha256=file_hash(args.manifest) if args.manifest else None,
                  seed_reference_ranges=ranges)
    torch.save(records, args.output / "substep_oracle.pt")
    if debug:
        torch.save(debug, args.output / "selected_raw_contacts.pt")
    write_json(args.output / "oracle.json", report)
    record_run(args.output, args, {"reference_sha256": reference.sha256,
                                   "compiled_physics": spec.audit()})
    say(phase="oracle", report=str(args.output / "oracle.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("continuous", "paired", "oracle"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--teacher", type=Path, default=TEACHER)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=49)
    parser.add_argument("--controls", type=int, default=24)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--proportions", type=float, nargs=4, default=PROPORTIONS)
    parser.add_argument("--split", choices=("train", "development", "qualification"), default="train")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--prior-split", type=Path)
    parser.add_argument("--snapshot-receipt", type=Path)
    parser.add_argument("--selected-k", type=int, choices=(1, 2, 5, 10))
    parser.add_argument("--budget", type=int, default=32768)
    parser.add_argument("--episode-offset", type=int, default=0)
    parser.add_argument("--previous-report", type=Path)
    parser.add_argument("--focus-from", type=Path)
    args = parser.parse_args()
    if args.num_envs < 4 or args.controls < 8 or args.rounds < 1:
        parser.error("Require four worlds, eight controls and one fixture round")
    if args.mode != "oracle" and not args.manifest:
        parser.error("Real Replay collection requires a split manifest")
    if args.mode == "oracle" and args.manifest is not None and args.split == "train":
        parser.error("Oracle temporal selection uses the registered development split")
    if args.mode == "oracle" and args.split == "qualification" and args.selected_k is None:
        parser.error("Independent Oracle requires the prior development K")
    if args.focus_from and (args.mode != "continuous" or args.split != "train"):
        parser.error("Right-contact replay feedback applies only to training data acquisition")
    if args.mode == "paired":
        receipt = read_json(args.snapshot_receipt) if args.snapshot_receipt else {}
        if receipt.get("status") != "PASS" or not receipt.get("cross_lane_qualified_for_fixture"):
            parser.error("Paired sampling requires the actual qualified snapshot fixture")
    experiment(args.seed)
    {"continuous": continuous, "paired": paired, "oracle": oracle_fixtures}[args.mode](args)


if __name__ == "__main__":
    main()
