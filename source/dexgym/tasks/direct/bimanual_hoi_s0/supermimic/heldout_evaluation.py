"""Evaluate a locked V1-F checkpoint on a seeded, previously unused Cube1 cohort."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from dexgym.algorithms.supermimic.dex_reference.common import RunningNorm
from dexgym.algorithms.supermimic.dex_reference.networks import Actor

from ..mdp import ACTION_DIM, OBSERVATION_DIM
from ..ppo_evaluate import geometry_depth
from .adaptive_reset import enable_full_reference
from .config import R0_REWARD, make_physical_env
from .contact_repair import identity as scene_identity, open_scene
from .evaluate import native_case
from .evaluation_manager import _NativePolicy, _provenance
from .online_training import write_json
from .task_adapter import CubeTask
from .train import LIBRARY


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def direction(rng):
    axis = rng.normal(size=3)
    return axis / np.linalg.norm(axis)


def cohort(env, seed, count):
    rng = np.random.default_rng(seed)
    nominal = env.reference.object_pose_ref[0]
    selected = []
    rejected = 0
    for draw in range(max(64, 24 * count)):
        translation = direction(rng) * rng.uniform(.0005, .002)
        rotation_degrees = direction(rng) * rng.uniform(.25, 1.5)
        pose = nominal.copy()
        pose[:3] += translation
        pose[3:] = (Rotation.from_rotvec(np.deg2rad(rotation_degrees)) * Rotation.from_quat(nominal[3:])).as_quat()
        depth = geometry_depth(env, 0, pose)
        if not np.isfinite(depth) or depth > .002:
            rejected += 1
            continue
        selected.append(dict(draw=draw, initial_pose_xyzw=pose.tolist(), translation_mm=(1000. * translation).tolist(),
                             rotation_vector_deg=rotation_degrees.tolist(), max_initial_penetration_mm=1000. * depth))
        if len(selected) == count:
            return selected, rejected
    raise ValueError(f"Only {len(selected)} of {count} requested initial poses passed collision checks")


def evaluate(args):
    start = perf_counter()
    asset, model, reference, starts = open_scene(args)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "heldout_evaluation.json").exists():
        raise FileExistsError("Final held-out evidence already exists")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    engine = payload["engine"]
    if payload["schema"] != 1 or engine["task_id"] != "bimanual_hoi_s0_cube1_supermimic_v1f":
        raise ValueError("Expected a V1-F Cube1 checkpoint")
    physical = make_physical_env(model, reference, starts, num_envs=1, device="cpu", seed=args.seed)
    enable_full_reference(physical)
    expected = payload["identity"]["physical"]
    actual = scene_identity(CubeTask(physical), asset, reference, "d0-object-centric-hybrid")
    identity_fields = ("reference_sha256", "scene_sha256", "mesh_sha256", "hand_scene_sha256",
                       "cube_asset_metadata_sha256", "control_substeps", "action", "termination",
                       "training_gravity", "physical_horizon")
    if any(expected[field] != actual[field] for field in identity_fields):
        raise ValueError("Held-out evaluation scene differs from the training checkpoint")
    actor = Actor(OBSERVATION_DIM, ACTION_DIM)
    actor.norm = RunningNorm(OBSERVATION_DIM, max_count=float("inf"))
    actor.load_state_dict(engine["modules"]["actor"])
    actor.eval()
    policy = _NativePolicy(actor).eval()
    configs, rejected = cohort(physical, args.seed, args.cases)
    provenance = _provenance(reference, actor, iteration=engine["iteration"], reward=R0_REWARD)
    write_json(args.output / "heldout_cohort.json", dict(
        seed=args.seed, attempted_geometries=len(configs) + rejected, rejected_geometries=rejected,
        min_translation_mm=.5, max_translation_mm=2., min_rotation_deg=.25, max_rotation_deg=1.5,
        reference_start_frame=0, clearance_max_penetration_mm=2., cases=configs, provenance=provenance,
        checkpoint=args.checkpoint.name, checkpoint_sha256=digest(args.checkpoint),
        training_task_version=payload["task_version"], selection_manifest=args.selection_sha256,
    ))
    trials = []
    for index, row in enumerate(configs):
        trace, report = native_case(asset, reference, starts, policy, R0_REWARD, 0, reference.control_intervals,
                                    initial_object_pose=np.asarray(row["initial_pose_xyzw"]), contact_substeps=True)
        path = args.output / f"case_{index:02d}.npz"
        np.savez_compressed(path, **trace)
        trials.append(dict(case=index, trace=path.name, sha256=digest(path), **report))
        observed = report["observed_control_intervals"]
        print(json.dumps(dict(case=index, observed=observed, complete=bool(report["complete"]),
                              qualified=bool(report["qualified_full_motion"]))), flush=True)
    result = dict(
        checkpoint=engine["iteration"], seed=args.seed, backend="Native MuJoCo", gravity_g=1.,
        cases=len(trials), complete=sum(row["complete"] for row in trials),
        qualified=sum(row["qualified_full_motion"] for row in trials),
        unexpected_drops=sum(row["unexpected_drops"] for row in trials),
        actual_solver_substeps=sum(row["physics_steps_from_clock"] for row in trials),
        elapsed_seconds=perf_counter() - start, trials=trials,
    )
    write_json(args.output / "heldout_evaluation.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "trials"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument("--selection-sha256", required=True)
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("--cases must be positive")
    torch.set_num_threads(1)
    evaluate(args)


if __name__ == "__main__":
    main()
