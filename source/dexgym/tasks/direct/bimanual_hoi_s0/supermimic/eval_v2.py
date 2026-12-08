"""Fixed-distribution 1g evaluation for the Remote Controller study."""

import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import statistics
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from ..ppo_evaluate import initialize_case, physical_case
from .adaptive_reset import enable_full_reference
from .next_steps_eval import wrist_statistics
from .online_dynamics import OnlineDynamics, has_contact_head
from .online_training import hash_file, version, write_json
from .remote_online import open_scene
from .task_adapter import CubeTask
from .v1g_evaluate import FULL_HORIZON, _bind_actor, _cohort, _make_env
from .online_observation import load_v1g_actor

STARTS = tuple(range(0, 1001, 40))
WINDOW = 200


def policy_reward(trace, length):
    rewards = np.asarray(trace.get("reward", []), dtype=np.float64)
    return float(rewards.sum() / length), float(rewards.mean()) if len(rewards) else None


def imagined_rewards(env, task, wm, policy, start, horizon):
    initialize_case(env, start)
    state, memory, history = task.read()
    result = []
    for _ in range(horizon):
        action = policy({"policy": task.context(state, memory, history, task.simulator_context)})
        goal = task.current_goal(memory)
        decoded = task.decode(action, memory, goal=goal)
        if bool(decoded.command_infeasible[0]):
            break
        issued = task.commands.encode(decoded.issued)
        previous = task.codec.decode(state)
        state = wm(state, issued, history, task.simulator_context)
        outcome = task.evaluate_transition(state, memory, decoded, goal=goal, previous=previous)
        result.append(float(outcome.scores.total[0]))
        memory = task.advance_memory(state, memory, action, issued, outcome, None)
        history = task.auxiliary(memory)
        if bool(outcome.transition.done[0]):
            break
    return result


def rollout(env, reference, policy, start, horizon, path, pose=None):
    trace, metrics, _ = physical_case(env, start, horizon, policy, initial_object_pose=pose, record_reward_terms=True)
    np.savez_compressed(path, **trace)
    depth = trace.get("penetration_m", np.empty((0, 3)))[:, 0] * 1000
    fixed, alive = policy_reward(trace, horizon)
    count = metrics["observed_control_intervals"]
    row = dict(start=start, survived=count, complete=metrics["complete"], failure=metrics["failure"],
               drops=metrics["unexpected_drops"], numerical=metrics["numerical_failure"],
               tracking=metrics["observed_time_metrics"], fixed_reward_per_control=fixed,
               observed_reward_per_control=alive, penetration_mm_p95=float(np.percentile(depth,95)) if count else None,
               penetration_mm_max=float(depth.max()) if count else None, trace=path.name)
    if count:
        row["wrist"] = wrist_statistics(path, reference, env.config.action.translation_m)
    return row, trace


def requested_residual_fractions(trace, reference, action):
    index = trace["frame_index"][1:]
    fingers = abs(trace["requested_finger_q"].reshape(-1, 40) - reference.q_ref[index]) / action.finger_rad
    wrist = trace["requested_wrist_pose"].reshape(-1, 2, 7)
    goal = reference.wrist_pose_ref[index]
    translation = np.linalg.norm(wrist[..., :3] - goal[..., :3], axis=-1) / action.translation_m
    current = Rotation.from_quat(wrist[..., 3:].reshape(-1, 4))
    target = Rotation.from_quat(goal[..., 3:].reshape(-1, 4))
    rotation = (current * target.inv()).magnitude().reshape(-1, 2) / action.rotation_rad
    return dict(fingers=fingers, wrist_translation=translation, wrist_rotation=rotation)


def summarize_residuals(windows):
    if not windows:
        return None
    components = {key: np.concatenate([window[key] for window in windows]) for key in windows[0]}
    return dict(
        p95_fraction_of_limit={key: float(np.percentile(value, 95, axis=0).max())
                               for key, value in components.items()},
        saturation_fraction={key: float((value >= .999).mean()) for key, value in components.items()},
    )


def evaluate_backend(args, name, scene, actor, reward, action, wm_weights, horizon, cohort, *, assisted=False,
                     labels=("zero", "actor")):
    model, reference, starts = scene
    device = "cpu" if name == "native" else args.warp_device
    actor.to(device)
    env = _make_env(model, reference, starts, device, FULL_HORIZON, reward_config=reward, action_config=action)
    enable_full_reference(env)
    window_frames = np.asarray(STARTS if args.smoke_windows is None else STARTS[:args.smoke_windows])
    compared = np.union1d(starts, window_frames)
    if not (reference.native_geometry_peak_depth_m[compared] <= .002).all():
        raise ValueError("The exact fixed evaluation distribution contains a geometry-rejected initial frame")
    env.starts = torch.as_tensor(compared, dtype=torch.long, device=env.device)
    task = CubeTask(env)
    wm = OnlineDynamics(model, env.device, geometry=env.hand_object_geometry, assisted=assisted,
                        contact_head=has_contact_head(wm_weights)).eval()
    wm.load_state_dict(wm_weights)
    result = {}
    for label in labels:
        policy = (lambda o: actor.simulation_action(o["policy"])) if label == "actor" else (
            lambda o: o["policy"].new_zeros((1, 52)))
        folder = args.output / name / label
        folder.mkdir(parents=True, exist_ok=True)
        windows, imagine, repeat, perturb = [], [], [], []
        window_depths = []
        window_residuals = []
        for start in window_frames:
            start = int(start)
            predicted = imagined_rewards(env, task, wm, policy, start, horizon)
            row, trace = rollout(env, reference, policy, start, WINDOW, folder / f"window_{start:04d}.npz")
            if row["survived"]:
                window_residuals.append(requested_residual_fractions(trace, reference, action))
            real = trace.get("reward", [])[:horizon]
            count = min(len(predicted), len(real))
            if len(trace.get("penetration_m", [])):
                window_depths.extend((1000 * trace["penetration_m"][:, 0]).tolist())
            imagine.append(dict(start=start, horizon=horizon, real=list(real), imagined=predicted,
                                signed_gap_per_control=float((sum(predicted)-sum(real))/horizon),
                                common_prefix=int(count), signed_gap_common_prefix=(
                                    float((sum(predicted[:count])-sum(real[:count]))/count) if count else None)))
            windows.append(row)
        trials = (2 if name == "native" else 5) if args.smoke_windows is None else 1
        nominal_traces = []
        for index in range(trials):
            row, trace = rollout(env, reference, policy, 0, FULL_HORIZON, folder / f"nominal_{index:02d}.npz")
            repeat.append(row)
            nominal_traces.append(trace)
        for case in cohort:
            index = case["candidate_index"]
            row, _ = rollout(env, reference, policy, 0, FULL_HORIZON, folder / f"perturb_{index:03d}.npz",
                             np.asarray(case["initial_pose_xyzw"]))
            perturb.append(dict(candidate_index=index, **row))
        bitwise = None
        if name == "native" and trials == 2:
            a,b = nominal_traces
            bitwise = a.keys() == b.keys() and all(
                a[key].dtype == b[key].dtype and a[key].shape == b[key].shape
                and a[key].tobytes() == b[key].tobytes() for key in a)
        counts = [x["survived"] for x in repeat]
        cohort_median = statistics.median([statistics.median(counts), *(x["survived"] for x in perturb)])
        result[label] = dict(windows=windows, nominal=repeat, perturbations=perturb,
                             median_survival=cohort_median, zero_frame_median=statistics.median(counts),
                             zero_frame_std=statistics.pstdev(counts), native_nominal_bitwise=bitwise,
                             fixed_distribution_return=statistics.fmean(x["fixed_reward_per_control"] for x in windows),
                             horizon_gap=statistics.fmean(x["signed_gap_per_control"] for x in imagine),
                             horizon_abs_gap=statistics.fmean(abs(x["signed_gap_per_control"]) for x in imagine),
                             window_penetration_p95_mm=float(np.percentile(window_depths,95)) if window_depths else None,
                             window_action=summarize_residuals(window_residuals), imagination=imagine)
        print(json.dumps(dict(backend=name, policy=label, median=cohort_median, first=counts)), flush=True)
    return result


@torch.inference_mode()
def run(args):
    before = perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    actor, identity = load_v1g_actor(args.actor)
    asset, model, reference, starts = open_scene(args.reference,args.qualification)
    if args.zero_only:
        # The zero-residual floor does not use the Actor, so it may be measured on another collision model
        # (and RSI qualification) of the same reference object; the Actor only supplies the reward/action contract and WM weights.
        identity = dict(identity, physical_identity=dict(
            identity["physical_identity"], asset_id=asset.asset_id, scene_sha256=hash_file(asset.scene_path),
            asset_manifest_sha256=hash_file(asset.manifest_path), collision_geom_count=asset.collision_geom_count,
            qualification_sha256=hash_file(args.qualification)))
    physical, reward, action = _bind_actor(identity,asset,reference,args.qualification)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if (payload["engine"]["iteration"] != identity["iteration"]
            or payload["identity"]["task_fingerprint"] != identity["task_fingerprint"]):
        raise ValueError("Actor and world-model checkpoint do not identify the same study run")
    training_actor = payload["engine"]["modules"]["actor"]
    measured_actor = actor.state_dict()
    if training_actor.keys() != measured_actor.keys() or any(
        not torch.equal(training_actor[key], value) for key, value in measured_actor.items()
    ):
        raise ValueError("Actor weights or normalizer differ from the selected training checkpoint")
    horizon = payload["identity"]["learner"]["horizon"]
    probe = _make_env(model,reference,starts,"cpu",FULL_HORIZON,reward_config=reward,action_config=action)
    cohort = _cohort(SimpleNamespace(model=model,reference=reference,batch=probe.batch))
    if len(cohort) != 12:
        raise ValueError("The shared perturbation cohort needs twelve legal initial poses")
    if args.smoke_windows is not None:
        cohort = cohort[:1]
    scene = (model,reference,starts)
    results = {}
    digest = dict(actor=hash_file(args.actor),checkpoint=hash_file(args.checkpoint))
    meta = dict(protocol="round3-eval-v2", reference_sha256=reference.sha256, physical=physical,
                checkpoint_sha256=digest, runtime=version(), gravity_g=1., horizon=horizon, cohort=cohort,
                window_controls=WINDOW, fixed_return_rule="reward summed over solved controls divided by 200",
                survival_rule="median of thirteen cases: median of nominal repeats plus 12 distinct perturbations",
                imagination_rule="undiscounted same-start H-step returns, zero after termination")
    for name in (("native","warp") if args.backend=="both" else (args.backend,)):
        results[name] = evaluate_backend(args,name,scene,actor,reward,action,payload["engine"]["modules"]["wm"],horizon,cohort,
                                         assisted=bool(payload["identity"].get("round3", {}).get("assistance")),
                                         labels=("zero",) if args.zero_only else ("zero", "actor"))
        write_json(args.output/"eval_v2.json",dict(meta,by_backend=results,elapsed_s=perf_counter()-before,status="MEASURED"))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("actor","checkpoint","reference","qualification","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--backend",choices=("native","warp","both"),default="both")
    parser.add_argument("--warp-device",default="cuda:0")
    parser.add_argument("--smoke-windows",type=int,choices=range(1,27))
    parser.add_argument("--zero-only",action="store_true",
                        help="Measure only the zero-residual floor on the selected collision model")
    run(parser.parse_args())


if __name__=="__main__":
    main()
