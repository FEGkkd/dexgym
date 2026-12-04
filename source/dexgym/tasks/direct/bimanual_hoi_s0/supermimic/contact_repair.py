"""Run the bounded Cube1 contact repair campaign with the shared SuperMimic engine."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter

import numpy as np
import torch

from dexgym.algorithms.supermimic.dex_reference.engine import SuperMimicEngine
from dexgym.algorithms.supermimic.dex_reference.execution import WorldModelGradientGraph

from ..assets import load_object_asset
from ..assets.build_assets import SOURCE_XML, _assemble
from ..cube1_reward_ab import shared_starts
from ..physics.contract import SUBSTEPS
from ..reference.cube1 import load_cube1_reference
from .codec import HybridStateCodec
from .config import PPO6000_SHA256, R0_REWARD, load_teacher, make_learner_config, make_physical_env
from .contact_sampling import collect_contact_pairs, freeze_contact_manifest
from .evaluate import write_json
from .exploration import StructuredExplorer
from .replay import CubeReplay, PhysicalReplayEnv
from .task_adapter import CubeTask
from .train import LIBRARY, TEACHER, file_hash, restore


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def experiment(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def open_scene(args):
    asset = load_object_asset("cube1")
    model = asset.load_model()
    reference, _ = load_cube1_reference(args.library, model)
    starts = shared_starts(args.library / "rsi_qualification.json", reference)
    return asset, model, reference, starts


def identity(task, asset, reference):
    physical = task.physical
    scene, meshes = _assemble(ground=False)
    return dict(
        reference_sha256=reference.sha256, teacher_sha256=PPO6000_SHA256,
        scene_sha256=sha256(scene.encode()).hexdigest(),
        mesh_sha256={name: sha256(value).hexdigest() for name, value in sorted(meshes.items())},
        hand_scene_sha256=file_hash(SOURCE_XML), cube_asset_metadata_sha256=file_hash(asset.metadata_path),
        num_envs=physical.num_envs, dynamics="cube1-v1e-issued-command-168d", learned_codec="hybrid",
        physics_context=task.simulator_context[0].tolist(), control_substeps=SUBSTEPS,
        action=asdict(physical.config.action), termination=asdict(physical.config.termination),
        training_gravity=physical.config.gravity, physical_horizon=physical.config.horizon, replay_schema=1,
    )


def record_run(output, args, scene_identity, **fields):
    write_json(output / "campaign_manifest.json", {
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "clean_source": not subprocess.check_output(["git", "status", "--porcelain"], text=True).strip(),
        "scene_identity": scene_identity, "seed": args.seed, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(torch.device(args.device)) if str(args.device).startswith("cuda") else None,
        "parameters": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                       if not callable(v)}, **fields,
    })


def build_engine(args, *, with_replay):
    asset, model, reference, starts = open_scene(args)
    checkpoint = args.checkpoint
    metadata = read_json(checkpoint.with_suffix(".json"))
    if file_hash(checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError("WM bytes differ from the checkpoint receipt")
    resume = metadata["identity"]
    count = resume["num_envs"] if with_replay else args.num_envs
    physical = make_physical_env(model, reference, starts, num_envs=count, device=args.device, seed=args.seed)
    wrapped = PhysicalReplayEnv(physical)
    task = CubeTask(physical, engine_env=wrapped, teacher=load_teacher(args.teacher, reference, args.device)[0],
                    replay_factory=lambda capacity: CubeReplay(capacity, wrapped))
    task.codec = HybridStateCodec(task.codec.geometry)
    task.explorer = StructuredExplorer(count, args.device, seed=args.seed + 100)
    config = make_learner_config(
        seed=args.seed, wm_only_iters=0, wm_window=4, wm_batch=384, wm_batches=3,
        kinematic_loss_weight=getattr(args, "keypoint_weight", .35), horizon=4,
    )
    engine = SuperMimicEngine(task, config, args.output)
    actual = identity(task, asset, reference)
    if dict(actual, num_envs=resume["num_envs"]) != resume or metadata["reward"] != asdict(R0_REWARD):
        raise ValueError("This campaign requires the original Cube1/R0 dynamics and controller")
    if with_replay:
        history = restore(engine, checkpoint, args.replay, actual, torch.device(args.device))
        if getattr(args, "execution_backend", "cuda_graph") == "cuda_graph":
            engine.wm_gradient_graph = WorldModelGradientGraph(engine)
    else:
        engine.load(checkpoint)
        history = None
    return engine, asset, reference, starts, actual, history


def collection(args):
    experiment(args.seed)
    if not args.smoke:
        if args.snapshot_receipt is None:
            raise ValueError("Contact collection requires the qualified same-world snapshot receipt")
        receipt = read_json(args.snapshot_receipt)
        if receipt["status"] != "PASS" or not receipt["cross_lane_qualified_for_fixture"]:
            raise ValueError("Formal cross-lane contact collection requires measured repeat qualification")
    # The acquisition path uses the exact migrated PPO actor independently of WM.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log = args.output.parent / f"{args.output.name}_runtime"
    if args.output.exists():
        raise FileExistsError(args.output)
    original_output = args.output
    args.output = log
    engine, asset, reference, starts, scene, _ = build_engine(args, with_replay=False)
    args.output = original_output
    probes = make_physical_env(asset.load_model(), reference, starts, num_envs=args.num_envs,
                               device=args.device, seed=args.seed + 801)
    if not args.smoke and (receipt["reference_sha256"], receipt["teacher_sha256"]) != (
        scene["reference_sha256"], scene["teacher_sha256"],
    ):
        raise ValueError("Snapshot receipt belongs to a different physical fixture")
    manifest = freeze_contact_manifest(probes, args.contact_manifest, seed=args.seed)
    previous = read_json(args.previous_report) if args.previous_report else None
    _, report = collect_contact_pairs(engine, probes, manifest, split=args.split, output=args.output,
                                      teacher=engine.actor, budget=args.physical_budget,
                                      extension=previous is not None, previous_report=previous,
                                      episode_offset=previous["original_episode_end_offset"] if previous else 0)
    record_run(args.output, args, scene, source_wm_sha256=file_hash(args.checkpoint),
               contact_manifest_sha256=file_hash(args.contact_manifest),
               attempted_controls=report["attempted_controls"], diagnostic_only=args.smoke)
    print(json.dumps(report, ensure_ascii=False))


def parser():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output", type=Path, required=True)
    common.add_argument("--library", type=Path, default=LIBRARY)
    common.add_argument("--teacher", type=Path, default=TEACHER)
    common.add_argument("--checkpoint", required=True, type=Path)
    common.add_argument("--num-envs", type=int, default=64)
    common.add_argument("--device", default="cuda:0")
    common.add_argument("--seed", type=int, default=49)
    common.add_argument("--contact-manifest", type=Path, required=True)
    modes = parser.add_subparsers(required=True)
    sample = modes.add_parser("collect", parents=[common], help="collect a registered split with actual dynamics")
    sample.add_argument("--split", choices=("train", "development", "qualification"), required=True)
    sample.add_argument("--physical-budget", type=int, default=100_000)
    sample.add_argument("--previous-report", type=Path)
    sample.add_argument("--snapshot-receipt", type=Path)
    sample.add_argument("--smoke", action="store_true", help="use a separate manifest for non-training diagnostics")
    sample.set_defaults(run=collection)
    return parser


if __name__ == "__main__":
    args = parser().parse_args()
    args.run(args)
