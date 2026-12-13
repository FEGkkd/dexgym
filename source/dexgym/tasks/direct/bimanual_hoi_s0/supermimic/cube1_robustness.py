"""Multi-start and perturbed-initial-state evaluation of one Cube1 actor on Native MuJoCo (CPU pool)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from ..ppo_evaluate import geometry_depth, physical_case
from .cube1_online import add_reference_arguments, open_cube1_scene
from .online_observation import load_v1g_actor
from .v1g_contract import REWARD_CONFIG, action_scales_for_saved_contract
from .v1g_evaluate import _make_env

SYMMETRIES = [Rotation.from_rotvec([0, 0, k * np.pi / 2]) * Rotation.from_rotvec([f * np.pi, 0, 0])
              for k in range(4) for f in (0, 1)]
_STATE = {}


# Deployment suite physics corners: (friction, mass, stiffness, damping) factors, assigned round robin.
DEPLOY_CORNERS = ((.7, .95, 1., 1.), (1.3, .95, 1., 1.), (.7, 1.05, 1., 1.), (1.3, 1.05, 1., 1.))


def _init(args):
    torch.set_num_threads(1)
    scene = open_cube1_scene(args["library"], args["clip"], args["window"], args["qualification"])
    actor, metadata = load_v1g_actor(Path(args["actor"]))
    _STATE.update(scene=scene, actor=actor.cpu().eval(), deploy=bool(args.get("deploy")),
                  action=action_scales_for_saved_contract(metadata["physical_identity"]["action"]))


def _errors(trace, reference):
    index = trace["frame_index"]
    actual = Rotation.from_quat(trace["actual_object_pose"][:, 3:])
    goal = Rotation.from_quat(reference.object_pose_ref[index, 3:])
    rotation = np.degrees((actual * goal.inv()).magnitude())
    symmetric = np.min([np.degrees((actual * (goal * s).inv()).magnitude()) for s in SYMMETRIES], axis=0)
    position = 1000 * np.linalg.norm(trace["actual_object_pose"][:, :3] - reference.object_pose_ref[index, :3], axis=1)
    return rotation, symmetric, position


def run_case(case):
    asset, model, reference, starts = _STATE["scene"]
    actor = _STATE["actor"]
    start = case["start"]
    controls = reference.control_intervals - start
    if _STATE["deploy"]:
        from copy import deepcopy

        model = deepcopy(model)
    env = _make_env(model, reference, starts, "cpu", controls, reward_config=REWARD_CONFIG,
                    action_config=_STATE["action"])
    if _STATE["deploy"]:
        from ..domain import DomainRandomization
        from ..perception import Perception

        env.perception = Perception()
        env.perception.arm_scale = 1.  # the real arm under the wrist
        env.domain = DomainRandomization(fixed=case["domain"])
        env.rng.manual_seed(20261210 + case["index"] + 100000 * case.get("variant", 0))
    pose = None if case.get("pose") is None else np.asarray(case["pose"])
    trace, report, _ = physical_case(env, start, controls,
                                     lambda observation: actor.simulation_action(observation["policy"]),
                                     initial_object_pose=pose)
    rotation, symmetric, position = _errors(trace, reference)
    over = np.flatnonzero(rotation > 30)
    failure = report.get("failure") or {}
    return dict(case, pose=None, controls=controls, held=report["observed_control_intervals"],
                complete=bool(report["complete"]), end_frame=int(trace["frame_index"][-1]),
                failure=None if not failure else dict(
                    frame=failure.get("frame_index"), dropped=failure.get("dropped"),
                    position_error_m=failure.get("position_error_m"),
                    rotation_error_deg=failure.get("rotation_error_deg")),
                rotation_deg_p50=float(np.median(rotation)), rotation_deg_p90=float(np.percentile(rotation, 90)),
                symmetric_rotation_deg_p50=float(np.median(symmetric)),
                position_mm_p50=float(np.median(position)), position_mm_p90=float(np.percentile(position, 90)),
                first_frame_rotation_over_30deg=None if not len(over) else int(trace["frame_index"][over[0]]),
                rotation_deg=rotation.round(2).tolist())


def perturbations(scene, start, count, position_mm, rotation_deg, seed):
    asset, model, reference, starts = scene
    from types import SimpleNamespace
    from ..physics.contract import Layout
    probe = SimpleNamespace(model=model, reference=reference, batch=SimpleNamespace(layout=Layout(model, object_asset=asset)))
    rng = np.random.default_rng(seed)
    nominal = reference.object_pose_ref[start]
    chosen = []
    for _ in range(2000):
        direction, axis = rng.normal(size=(2, 3))
        offset = direction / np.linalg.norm(direction) * rng.uniform(*position_mm) / 1000
        rotvec = axis / np.linalg.norm(axis) * np.radians(rng.uniform(*rotation_deg))
        pose = nominal.copy()
        pose[:3] += offset
        pose[3:] = (Rotation.from_rotvec(rotvec) * Rotation.from_quat(nominal[3:])).as_quat()
        depth = geometry_depth(probe, start, pose)
        if np.isfinite(depth) and depth <= .002:
            chosen.append(dict(start=start, offset_mm=(1000 * offset).tolist(), rotvec_deg=np.degrees(rotvec).tolist(),
                               pose=pose.tolist()))
            if len(chosen) == count:
                break
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_reference_arguments(parser)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-stride", type=int, default=25)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--deploy", action="store_true",
                        help="Full sensing perturbations and one fixed physics corner per case")
    parser.add_argument("--variant", type=int, default=0,
                        help="Re-test suite: N > 0 shifts the start grid and reseeds perturbations and sensing")
    args = parser.parse_args()
    shared = dict(library=args.library, clip=args.clip, window=args.window, qualification=args.qualification,
                  deploy=args.deploy,
                  actor=str(args.actor))
    _init(shared)
    scene = _STATE["scene"]
    reference, starts = scene[2], scene[3]
    cases = []
    offset = (args.variant * 7) % args.start_stride
    for target in range(offset, reference.control_intervals - 50, args.start_stride):
        start = int(starts[np.argmin(np.abs(starts - target))])
        if not any(c["start"] == start for c in cases):
            cases.append(dict(group="multi_start", start=start))
    for name, position, rotation, seed in (("perturb_small", (.5, 2.), (.25, 1.5), 20261206),
                                           ("perturb_medium", (2., 5.), (2., 5.), 20261207),
                                           ("perturb_large", (5., 10.), (5., 10.), 20261208)):
        for case in perturbations(scene, 0, 12, position, rotation, seed + 1000 * args.variant):
            cases.append(dict(group=name, **case))
    if args.deploy:
        for index, case in enumerate(cases):
            case.update(index=index, domain=DEPLOY_CORNERS[index % len(DEPLOY_CORNERS)])
            if args.variant:
                case["variant"] = args.variant
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(shared,)) as pool:
        results = list(pool.map(run_case, cases))
    (args.output / "robustness.json").write_text(json.dumps(dict(actor=str(args.actor), cases=results), indent=1))
    for group in dict.fromkeys(row["group"] for row in results):
        rows = [row for row in results if row["group"] == group]
        print(group, len(rows), "complete", sum(r["complete"] for r in rows),
              "held_fraction_mean", round(float(np.mean([r["held"] / r["controls"] for r in rows])), 3),
              "rot_p50_median", round(float(np.median([r["rotation_deg_p50"] for r in rows])), 1), flush=True)


if __name__ == "__main__":
    main()
