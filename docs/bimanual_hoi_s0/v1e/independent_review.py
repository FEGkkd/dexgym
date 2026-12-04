"""Independent evidence checks for Cube1 V1-E.

The default command reads the archived PPO6000 traces without DexGym or NumPy.
Pass --native for a fresh CPU Native MuJoCo replay through the V1-D physics
environment. Run with PYTHONPATH=source from the DexGym worktree.
"""

import argparse
import ast
from hashlib import file_digest
import json
from math import acos, degrees, fsum, isclose, isfinite, prod, sqrt
from pathlib import Path
from struct import iter_unpack
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "docs/bimanual_hoi_s0/v1d/evidence/cube1_formal_seed49_06000"
ARCHIVE = EVIDENCE / "evaluation/update_06000"
LIBRARY = ROOT / "data/hoi/processed/cube1_1085186d_000165_000543"
TEACHER = ROOT / "models/bimanual_hoi_s0/cube1_v1d_seed49_update_006000.pt"
PPO_DIGEST = "778b2da62a7ba0d38edcf39fee1e4ee7eedf41ad5bd5b43a17b3ab89b18c8102"
REFERENCE_DIGEST = "c0987110aa97649ecdc5a59dc4d67eb006f15b095dacfdf31fa470f2f022ebf8"
DT = .02
PHYSICS_DT = .002
LIMITS = (15., 30., 15., 30.)
FORMATS = {"<f4": "<f", "<f8": "<d", "<i8": "<q", "|b1": "<?"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def array(archive, name, *, flatten=False):
    """Read only the numeric C-order NPY fields in the audit contract."""
    with archive.open(f"{name}.npy") as stream:
        require(stream.read(8) == b"\x93NUMPY\x01\x00", f"Unexpected NPY version for {name}")
        header_size = int.from_bytes(stream.read(2), "little")
        header = ast.literal_eval(stream.read(header_size).decode("latin-1").strip())
        require(not header["fortran_order"], f"Unexpected array order for {name}")
        flat = [value for (value,) in iter_unpack(FORMATS[header["descr"]], stream.read())]
    shape = header["shape"]
    require(len(flat) == prod(shape), f"Inconsistent array size for {name}")
    if flatten:
        return flat
    if len(shape) == 2:
        _, width = shape
        return [flat[index:index + width] for index in range(0, len(flat), width)]
    require(len(shape) <= 1, f"Unexpected array rank for {name}")
    return flat if shape else flat[0]


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def rotation_error_degrees(actual, expected):
    norm = sqrt(fsum(x * x for x in actual)) * sqrt(fsum(x * x for x in expected))
    return degrees(2 * acos(min(1., abs(fsum(a * b for a, b in zip(actual, expected, strict=True))) / norm)))


def object_metrics(actual, expected):
    require(len(actual) == len(expected), "Pose and reference count mismatch")
    position, rotation = [], []
    for pose, ref in zip(actual, expected, strict=True):
        require(len(pose) == len(ref) == 7 and all(isfinite(value) for value in (*pose, *ref)), "Invalid pose")
        position.append(1000 * sqrt(fsum((a - b) ** 2 for a, b in zip(pose[:3], ref[:3], strict=True))))
        rotation.append(rotation_error_degrees(pose[3:], ref[3:]))
    if not position:
        return {name: None for name in ("position_rmse_mm", "position_p95_mm", "rotation_rmse_deg", "rotation_p95_deg")}
    return {
        "position_rmse_mm": sqrt(fsum(value * value for value in position) / len(position)),
        "position_p95_mm": percentile(position, .95),
        "rotation_rmse_deg": sqrt(fsum(value * value for value in rotation) / len(rotation)),
        "rotation_p95_deg": percentile(rotation, .95),
    }


def trace_summary(trace, reference, horizon):
    frames = trace["frame_index"]
    time = trace["physical_time_s"]
    observed = len(frames) - 1
    require(0 <= observed <= horizon, "Observed interval count outside the planned window")
    require(len(time) == len(trace["actual_object_pose"]) == len(frames), "Mismatched trace lengths")
    require(frames == list(range(frames[0], frames[0] + observed + 1)), "Discontinuous reference cursor")
    require(0 <= frames[0] <= frames[-1] < len(reference), "Reference index out of bounds")
    require(all(isfinite(value) for value in time), "Nonfinite solver clock")
    errors = [abs((b - a) - DT) for a, b in zip(time[:-1], time[1:], strict=True)]
    require(max(errors, default=0.) <= 2e-5, "Physical clock discontinuity or reset")
    require(isclose(trace["gravity_g"], 1., abs_tol=1e-8)
            and all(isclose(value, expected, abs_tol=1e-6)
                    for value, expected in zip(trace["gravity_vector_m_s2"], (0., 0., -9.81), strict=True)),
            "Recorded solver gravity differs from 1g")
    events = {}
    for name in ("failure", "dropped", "numerical_failure", "overflow", "reference_end", "truncated"):
        flags = trace[name]
        require(len(flags) == observed, f"{name} interval count mismatch")
        require(not any(flags[:-1]), f"{name} occurred before the final attempted interval")
        events[name] = sum(flags)
    if observed == horizon:
        require(events["reference_end"] + events["truncated"] + events["failure"] >= 1,
                "Recorded trace has no terminal event at the planned horizon")
    valid = observed == horizon and not (events["failure"] or events["dropped"]
                                          or events["numerical_failure"] or events["overflow"])
    metrics = object_metrics(trace["actual_object_pose"][1:], [reference[frame] for frame in frames[1:]])
    return dict(start_frame=frames[0], planned=horizon, observed=observed,
                elapsed_solver_seconds=time[-1] - time[0],
                physical_substeps=round((time[-1] - time[0]) / PHYSICS_DT),
                max_control_clock_error_s=max(errors, default=0.), gravity_vector_m_s2=trace["gravity_vector_m_s2"],
                terminal_counts=events, completed=valid, metrics=metrics,
                passed=valid and all(value <= limit for value, limit in zip(metrics.values(), LIMITS, strict=True)))


TRACE_NAMES = ("frame_index", "physical_time_s", "actual_object_pose", "gravity_g", "gravity_vector_m_s2",
               "failure", "dropped", "numerical_failure", "overflow", "reference_end", "truncated")


def read_trace(path):
    with ZipFile(path) as archive:
        frames = array(archive, "frame_index")
        return {"frame_index": frames, **{key: array(archive, key) for key in TRACE_NAMES[1:5]},
                **{key: array(archive, key) if len(frames) > 1 else [] for key in TRACE_NAMES[5:]}}


def reference_object_poses(library):
    source = library / "robot_reference_50hz.npz"
    require(digest(source) == REFERENCE_DIGEST, "Robot reference hash mismatch")
    with ZipFile(source) as archive:
        data = array(archive, "object_pose_ref")
        require(len(data) == 641, "Expected 641 reference states")
        # The source is XYZ/WXYZ, the trace is XYZ/XYZW. Quaternion polarity is immaterial.
        return [entry[:3] + entry[4:] + entry[3:4] for entry in data]


def archive_review(library, teacher):
    require(digest(teacher) == PPO_DIGEST, "PPO6000 checkpoint hash mismatch")
    hashes = read_json(EVIDENCE / "sha256.json")
    reference = reference_object_poses(library)
    cases = []
    paths = [(ARCHIVE / "native_full_ppo.npz", 640)]
    paths.extend((path, 50) for path in sorted(ARCHIVE.glob("native_[0-9][0-9][0-9][0-9]_ppo.npz")))
    paths.extend((path, 150) for path in sorted(ARCHIVE.glob("native_3s_????_ppo.npz")))
    require(len(paths) == 13, "Archive is missing a fixed evaluation window")
    for path, horizon in paths:
        require(digest(path) == hashes[path.relative_to(ROOT).as_posix()], f"Trace hash mismatch for {path.name}")
        cases.append(trace_summary(read_trace(path), reference, horizon))
    full = cases[0]
    require(full["start_frame"] == 0 and full["terminal_counts"]["reference_end"] == 1 and full["passed"],
            "Archived PPO6000 did not pass all full-motion checks")
    raw_report = read_json(ARCHIVE / "native_replay.json")["full_reference"]["ppo"]
    archived = raw_report["observed_time_metrics"]["object"]
    values = [archived["position_mm"][key] for key in ("rms", "p95")]
    values.extend(archived["rotation_deg"][key] for key in ("rms", "p95"))
    for result, rounded in zip(full["metrics"].values(), values, strict=True):
        require(isclose(result, rounded, rel_tol=0, abs_tol=3e-5), "Recomputed full-trace metric differs")
    return dict(checkpoint_sha256=PPO_DIGEST, reference_sha256=REFERENCE_DIGEST, full=full,
                windows={str(h): window_summary(case for case in cases[1:] if case["planned"] == h)
                         for h in (50, 150)},
                archived_gravity_evidence="solver vector and 6400-step clock recorded in hashed trace")


def window_summary(cases):
    rows = list(cases)
    return {"complete": sum(row["completed"] for row in rows),
            "precision_pass": sum(row["passed"] for row in rows), "count": len(rows), "cases": rows}


def raw_full_physical_quality(path, observed):
    if not observed:
        return {}
    with ZipFile(path) as archive:
        penetration = array(archive, "penetration_m")
        action = array(archive, "bounded_action", flatten=True)
        commands = array(archive, "sampled_action", flatten=True)
        has_loads = "contact_region_load_n.npy" in archive.namelist()
        load = array(archive, "contact_region_load_n", flatten=True) if has_loads else []
    require(len(action) == len(commands) == observed * 52 and len(penetration) == observed,
            "Physical-quality arrays disagree with observed intervals")
    depth = {name: max(row) * 1000 for name, row in zip(("hand_object", "self", "cross_hand"),
                                                       zip(*penetration, strict=True), strict=True)}
    result = dict(maximum_penetration_mm=depth,
                  bounded_saturation_fraction=sum(abs(value) >= .999 for value in action) / len(action),
                  raw_saturation_fraction=sum(abs(value) >= .999 for value in commands) / len(commands))
    if has_loads:
        require(len(load) == observed * 10 * 12, "500 Hz contact denominator differs from the physical clock")
        require(all(isfinite(value) and value >= 0 for value in load), "Invalid solved normal load")
        contact = [(max(load[index:index + 6]) > .05, max(load[index + 6:index + 12]) > .05)
                   for index in range(0, len(load), 12)]
        result["loaded_contact_substeps"] = dict(left=sum(left for left, _ in contact),
                                                 right=sum(right for _, right in contact),
                                                 both=sum(left and right for left, right in contact),
                                                 total=len(contact))
    return result


def physical_evaluation(directory, library, archive):
    """Recompute fixed-start Native tracking metrics from supplied raw solver traces."""
    report = read_json(directory / "evaluation.json")
    require(report["backend"] == "Native MuJoCo" and report["gravity_g"] == 1.
            and report["reference_sha256"] == REFERENCE_DIGEST, "Unmatched physical evaluation metadata")
    reference = reference_object_poses(library)

    def audit(path, start, horizon, reported):
        trace = trace_summary(read_trace(path), reference, horizon)
        require(trace["start_frame"] == reported["start_frame"] == start,
                f"Unmatched physical start for {path.name}")
        require(trace["observed"] == reported["observed_control_intervals"]
                and trace["planned"] == reported["planned_control_intervals"]
                and trace["completed"] == reported["complete"]
                and trace["passed"] == reported["tracking_gate_pass"],
                f"Physical outcome disagrees with raw evidence for {path.name}")
        require(reported["mid_episode_resets"] == reported["clock_discontinuities"] == 0,
                f"Unclean solver clock for {path.name}")
        close_number(trace["elapsed_solver_seconds"], reported["actual_duration_s"], "solver time", tolerance=2e-5)
        metrics = reported["observed_time_metrics"]
        if metrics is not None:
            for field, quantity in (("position", "mm"), ("rotation", "deg")):
                for stat, reported_key in (("rmse", "rms"), ("p95", "p95")):
                    close_number(trace["metrics"][f"{field}_{stat}_{quantity}"],
                                 metrics["object"][f"{field}_{quantity}"][reported_key], f"{path.name}/{field}/{stat}")
        trace["sha256"] = digest(path)
        return trace

    full_path = directory / "native_full_actor.npz"
    full = audit(full_path, 0, len(reference) - 1, report["full"])
    full["physical_quality"] = raw_full_physical_quality(full_path, full["observed"])
    measured = report["full"]["observed_time_metrics"]
    if measured is not None:
        independent = full["physical_quality"]
        for name, depth in independent["maximum_penetration_mm"].items():
            close_number(depth, measured["max_penetration_mm"][name], f"full/{name} penetration")
        close_number(independent["bounded_saturation_fraction"], measured["bounded_action_saturation"],
                     "full/bounded saturation")
        if counts := independent.get("loaded_contact_substeps"):
            quality = report["full"]["physical_quality"]
            require(counts["total"] == quality["physical_substeps"], "Physical-quality substep denominator differs")
            for label in ("left", "right", "both"):
                close_number(counts[label] / counts["total"], quality[f"{label}_loaded_contact_ratio"],
                             f"full/{label} loaded contact", tolerance=1e-9)
    windows = {}
    for horizon in (50, 150):
        key = str(horizon)
        expected = [case["start_frame"] for case in archive["windows"][key]["cases"]]
        recorded = report["windows"][key]
        windows[key] = window_summary(audit(directory / f"native_{horizon:03d}_{frame:04d}.npz",
                                            frame, horizon, case)
                                      for frame, case in zip(expected, recorded["cases"], strict=True))
        for field in ("complete", "precision_pass", "count"):
            require(windows[key][field] == recorded[field], f"Native horizon {horizon} {field} count differs")
    return dict(full=full, windows=windows, evaluation_sha256=digest(directory / "evaluation.json"))


def free_fall_check(model, layout, mujoco, np):
    data = mujoco.MjData(model)
    q, v, body = layout.object_qpos, layout.object_qvel, layout.object_body_id
    data.qpos[q] = (1., 1., 4., 1., 0., 0., 0.)
    mujoco.mj_forward(model, data)
    initial = data.qpos[q].copy()
    for _ in range(10):
        mujoco.mj_step(model, data)
        require(all(layout.object_geom_id not in contact.geom
                    for contact in data.contact), "Free-fall probe had an object contact")
    measured_acceleration = data.qvel[v][:3] / data.time
    require(np.allclose(measured_acceleration, (0., 0., -9.81), rtol=0, atol=.002),
            "The native Cube1 does not accelerate at 1g")
    require(model.body_gravcomp[body] == 0 and np.allclose(data.qfrc_applied[v], 0.)
            and np.allclose(data.xfrc_applied[body], 0.), "The native object receives a compensating force")
    return dict(gravity_model_m_s2=model.opt.gravity.tolist(), acceleration_m_s2=measured_acceleration.tolist(),
                physical_substeps=round(data.time / model.opt.timestep),
                z_displacement_m=float(data.qpos[q][2] - initial[2]))


def native_case(env, policy, frame, horizon, reference):
    from dexgym.tasks.direct.bimanual_hoi_s0.env import CommandInfeasible

    require(env.config.horizon == horizon and env.config.gravity == 1., "Native case has the wrong physical contract")
    trace = {key: [] for key in TRACE_NAMES}
    solver = env.batch.physics.data[0]
    clock = lambda: float(solver.time)
    trace["gravity_g"] = env.config.gravity
    trace["gravity_vector_m_s2"] = env.model.opt.gravity.tolist()

    def record_state(index):
        trace["frame_index"].append(index)
        trace["physical_time_s"].append(clock())
        trace["actual_object_pose"].append(env._state.object_pose[0].tolist())

    observation = env.reset(frames=frame)
    record_state(frame)
    exception = None
    for _ in range(horizon):
        try:
            transition = env.step(policy(observation), auto_reset=False)
        except (CommandInfeasible, RuntimeError, FloatingPointError) as error:
            exception = str(error)
            break
        outcome = transition.transition
        record_state(int(outcome.progress.cursor[0]))
        trace["failure"].append(bool(outcome.failure[0]))
        trace["dropped"].append(bool(transition.dropped[0]))
        trace["numerical_failure"].append(bool(outcome.numerical_failure[0]))
        trace["overflow"].append(bool(transition.contacts.overflow[0]))
        trace["reference_end"].append(bool(outcome.reference_end[0]))
        trace["truncated"].append(bool(outcome.truncated[0]))
        observation = transition.observation
        if bool(outcome.done[0]):
            break
    result = trace_summary(trace, reference, horizon)
    result["solver_exception"] = exception
    return result


def fixed_protocol_frames(eligible, count=6):
    require(len(eligible) >= count, "Native horizon has fewer qualified starts than the fixed protocol")
    return [eligible[index * (len(eligible) - 1) // (count - 1)] for index in range(count)]


def native_review(library, teacher, actor_checkpoint=None):
    import mujoco
    import numpy as np
    import torch

    from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
    from dexgym.tasks.direct.bimanual_hoi_s0.cube1_formal import reward_settings
    from dexgym.tasks.direct.bimanual_hoi_s0.cube1_reward_ab import shared_starts
    from dexgym.tasks.direct.bimanual_hoi_s0.cube1_tracking import make_env
    from dexgym.tasks.direct.bimanual_hoi_s0.ppo_train import load_checkpoint_models, to_observation
    from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import load_cube1_reference
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.task_adapter import ExactPPOActor

    require(digest(teacher) == PPO_DIGEST, "PPO6000 checkpoint hash mismatch")
    torch.set_num_threads(1)
    asset = load_object_asset("cube1")
    model = asset.load_model()
    reference, _ = load_cube1_reference(library, model)
    poses = reference_object_poses(library)
    starts = shared_starts(library / "rsi_qualification.json", reference)
    reward_config = reward_settings(read_json(ARCHIVE / "review.json")["reward"])
    def native_env(horizon):
        env = make_env(asset.load_model(), reference, starts, 1, 1., device="cpu", reward_config=reward_config)
        env.set_curriculum(horizon, 1.)
        return env

    full_horizon = reference.control_intervals
    full_env = native_env(full_horizon)
    gravity = free_fall_check(full_env.model, full_env.batch.layout, mujoco, np)
    window_envs = {horizon: native_env(horizon) for horizon in (50, 150)}
    fixed_starts = {horizon: fixed_protocol_frames(env.starts.tolist()) for horizon, env in window_envs.items()}
    ppo, _, metadata = load_checkpoint_models(teacher, "cpu")
    require((metadata["update"], metadata["transitions"], metadata["horizon"], metadata["gravity"],
             metadata["reference_sha256"]) == (6000, 1_572_864_000, 150, 1., REFERENCE_DIGEST),
            "PPO6000 checkpoint metadata mismatch")
    ppo.eval()

    def ppo_action(obs):
        return ppo(to_observation(obs))

    policy, checkpoint, actor_evidence = ppo_action, teacher, None
    if actor_checkpoint is not None:
        from copy import deepcopy

        payload = torch.load(actor_checkpoint, map_location="cpu", weights_only=False)
        require(payload["task_id"] == "bimanual_hoi_s0_cube1_supermimic_v1e", "Unknown actor checkpoint task")
        policy = ExactPPOActor(deepcopy(ppo)).eval()
        original = {name: value.clone() for name, value in policy.state_dict().items()}
        policy.load_state_dict(payload["modules"]["actor"], strict=True)
        checkpoint = actor_checkpoint
        changed = [name for name, value in policy.state_dict().items() if not torch.equal(original[name], value)]
        buffer_names = {name for name, _ in policy.named_buffers()}
        norm_names = sorted(name for name in original if "normalizer" in name or "normalization" in name)
        normalization_env = window_envs[150]
        normalization_frames = fixed_starts[150]
        with torch.inference_mode():
            test_observations = torch.cat([normalization_env.reset(frames=frame) for frame in normalization_frames])
            maximum_raw_action_difference = float((policy(test_observations) - ppo_action(test_observations)).abs().max())
        actor_evidence = dict(identical_teacher_state=not changed, changed_state_keys=changed,
                              changed_normalization_keys=sorted(set(changed) & set(norm_names)),
                              changed_parameter_keys=sorted(set(changed) - buffer_names),
                              normalization_keys=norm_names, sampled_physical_observations=len(test_observations),
                              observation_probe_horizon=normalization_env.config.horizon,
                              observation_probe_frames=normalization_frames,
                              maximum_raw_action_difference=maximum_raw_action_difference)

    with torch.inference_mode():
        full = native_case(full_env, policy, 0, full_horizon, poses)
        windows = {str(horizon): window_summary(native_case(env, policy, frame, horizon, poses)
                                                for frame in fixed_starts[horizon])
                   for horizon, env in window_envs.items()}
    return dict(backend="Native MuJoCo CPU", checkpoint_sha256=digest(checkpoint), free_fall=gravity,
                full=full, windows=windows, actor_evidence=actor_evidence)


def close_number(a, b, name, tolerance=5e-4):
    if a is None or b is None:
        require(a is None and b is None, f"Missing or unexpected {name}")
    else:
        require(isclose(a, b, rel_tol=0., abs_tol=tolerance), f"{name} differs ({a} versus {b})")


def torch_arrays(item):
    if isinstance(item, dict):
        return {key: torch_arrays(value) for key, value in item.items()}
    return item.detach().cpu().numpy() if hasattr(item, "detach") else item


def pose_rotation_vectors(source, target, np, Rotation):
    leading = source.shape[:-2]
    source = source.reshape(-1, 3, 3)
    target = target.reshape(-1, 3, 3)
    valid = (np.isfinite(source) & np.isfinite(target)).all(axis=(1, 2))
    result = np.full((len(source), 3), np.nan)
    if valid.any():
        result[valid] = (Rotation.from_matrix(target[valid]) * Rotation.from_matrix(source[valid]).inv()).as_rotvec()
    return result.reshape(*leading, 3)


def state_object_rotation(states):
    return states[..., 119:128].reshape(*states.shape[:-1], 3, 3)


def native_landmarks(states, model, layout, mujoco, np, Rotation):
    if not len(states):
        return np.empty((0, 2, 21, 3))
    data = mujoco.MjData(model)
    anchors = layout.joint_ids.reshape(2, 5, 4)[..., [0, 2, 3]]
    wrist_rotation = states[:, 86:104].reshape(-1, 3, 3)
    wrist_quat = Rotation.from_matrix(wrist_rotation).as_quat(scalar_first=True).reshape(-1, 2, 4)
    wrist_position = states[:, 80:86].reshape(-1, 2, 3)
    wrists = np.concatenate((wrist_position, wrist_quat), axis=-1)
    landmarks = []
    for row, wrist in zip(states, wrists, strict=True):
        data.qpos[layout.finger_qpos] = row[:40]
        data.qpos[layout.wrist_qpos] = wrist
        mujoco.mj_kinematics(model, data)
        points = np.concatenate((data.xanchor[anchors], data.site_xpos[layout.tip_ids][..., None, :]), axis=2)
        landmarks.append(np.concatenate((data.xpos[layout.wrist_ids][:, None, :], points.reshape(2, 20, 3)), axis=1))
    return np.stack(landmarks)


def prediction_evidence(raw, reported, np, Rotation):
    import mujoco

    from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
    from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout

    model = load_object_asset("cube1").load_model()
    layout = Layout(model)
    require(len(raw["input"]) == reported["requested_windows"], "Prediction requested-window count differs")
    anchors = np.stack((raw["episode_id"], raw["reference_cursor"]), axis=1)
    require(len(np.unique(anchors, axis=0)) == reported["distinct_episode_cursor_pairs"]
            and len(np.unique(raw["episode_id"])) == reported["distinct_episode_ids"],
            "Prediction episode diversity differs")
    thresholds = {1: (2., 2., 2.), 4: (5., 5., 4.), 8: (10., 10., 8.)}
    rows = {}
    for horizon, limits in thresholds.items():
        step = raw["steps"][str(horizon)]
        receipt = reported["horizons"][str(horizon)]
        reference_states = step["measured"]
        groups = step["groups"]
        broad = groups["all"]
        require(all(np.count_nonzero(mask) == receipt["denominators"][name]
                    and not np.any(mask & ~broad) for name, mask in groups.items()), "Prediction denominator differs")
        measures = ("object_position_mm", "object_rotation_deg", "keypoint_mm")
        require(tuple(receipt["thresholds"][name] for name in measures) == limits, "Prediction limits differ")
        oracle_keypoints = native_landmarks(reference_states[broad], model, layout, mujoco, np, Rotation)
        all_predictors = {}
        for label in ("world_model", "persistence", "constant_velocity"):
            prediction = step[label]
            finite = np.isfinite(prediction).all(axis=1)
            position = np.linalg.norm(prediction[:, 116:119] - reference_states[:, 116:119], axis=1) * 1000
            rotation = np.full(len(position), np.nan)
            rotation[finite] = np.linalg.norm(pose_rotation_vectors(
                state_object_rotation(prediction[finite]), state_object_rotation(reference_states[finite]), np, Rotation,
            ), axis=1) * 180 / np.pi
            keypoint = np.full(len(position), np.nan)
            predicted_keypoints = native_landmarks(prediction[broad & finite], model, layout, mujoco, np, Rotation)
            keypoint[broad & finite] = np.linalg.norm(predicted_keypoints - oracle_keypoints[finite[broad]],
                                                    axis=-1).max(axis=(1, 2)) * 1000
            by_group = {}
            for group, mask in groups.items():
                recomputed = {}
                for field, value in zip(measures, (position, rotation, keypoint), strict=True):
                    selected = value[mask]
                    valid = selected[np.isfinite(selected)]
                    row = dict(count=len(valid), nonfinite=len(selected) - len(valid),
                               p95=float(np.percentile(valid, 95)) if len(valid) else None)
                    original = receipt["predictors"][label][group][field]
                    require(row["count"] == original["count"] and row["nonfinite"] == original["nonfinite"],
                            f"Finite sample count differs for {label}/{group}/{field}")
                    close_number(row["p95"], original["p95"], f"prediction p95 {horizon}/{label}/{group}/{field}")
                    recomputed[field] = row
                by_group[group] = recomputed
            all_predictors[label] = by_group
        targets = all_predictors["world_model"]["all"]
        passed = all(targets[name]["p95"] is not None and targets[name]["p95"] <= limit
                     and not targets[name]["nonfinite"] for name, limit in zip(measures, limits, strict=True))
        require(passed == receipt["pass"], f"Prediction status differs at horizon {horizon}")
        rows[str(horizon)] = dict(passed=passed, denominators=receipt["denominators"], predictors=all_predictors)
    return rows


def response_metrics(model, actual, noise, eligible, floor, epsilon, np):
    physical_norm = np.linalg.norm(actual, axis=-1)
    repeat_norm = np.linalg.norm(noise, axis=-1)
    strong = eligible & (epsilon * physical_norm >= np.maximum(floor, 5. * repeat_norm))
    finite = np.isfinite(model).all(axis=-1)
    compared = strong & finite
    sample = np.flatnonzero(compared)
    dominant = np.argmax(np.abs(actual[sample]), axis=-1)
    sign = (np.sign(model[sample, dominant]) == np.sign(actual[sample, dominant]))
    vector_size = np.linalg.norm(model[sample], axis=-1)
    dot = (model[sample] * actual[sample]).sum(axis=-1)
    cosine = dot / (np.maximum(vector_size, 1e-8) * np.maximum(physical_norm[sample], 1e-8))
    relative = np.linalg.norm(model[sample] - actual[sample], axis=-1) / np.maximum(physical_norm[sample], 1e-12)
    return dict(eligible=int(eligible.sum()), strong_response=int(strong.sum()),
                nonfinite_model_response=int((strong & ~finite).sum()), compared=len(sample),
                direction_agreement=float(sign.mean()) if len(sample) else None,
                positive_dot_fraction=float((cosine > 0.).mean()) if len(sample) else None,
                cosine_median=float(np.median(cosine)) if len(sample) else None,
                relative_magnitude_error_median=float(np.median(relative)) if len(sample) else None,
                repeat_noise_p95=float(np.percentile(repeat_norm[eligible], 95)) if eligible.any() else None)


def overall_gradient_counts(flags, selected):
    valid = selected & flags["valid"]
    return dict(planned=int(selected.sum()), valid_complete_nonterminal=int(valid.sum()),
                controller_switch_or_curvature=int((valid & ~flags["controller_modes"]).sum()),
                contact_region_change=int((valid & ~flags["contact_modes"]).sum()),
                no_executed_action_excitation=int((valid & ~flags["excited"]).sum()))


def gradient_evidence(raw, reported, np, Rotation):
    thresholds = reported["thresholds"]
    require(thresholds == dict(direction_agreement=.80, cosine_median=.70, minimum_responses=24),
            "Physical gradient thresholds differ")
    epsilon = reported["epsilon_raw_action"]
    directions, frames = raw["probe_direction_id"], raw["start_frame"]
    expected_directions = reported["single_axes"] + reported["multi_axis_directions"]
    require(expected_directions == 60 and np.array_equal(np.unique(directions), np.arange(60)),
            "Expected 52 axes and eight mixed probes")
    basis = raw["directions"]
    require(basis.shape == (60, 52) and np.array_equal(basis[:52], np.eye(52))
            and np.all(np.count_nonzero(basis[52:], axis=1) >= 2)
            and np.allclose(np.linalg.norm(basis[52:], axis=1), 1., rtol=0., atol=1e-6),
            "Physical probes do not span the declared raw-action basis")
    require(len(np.unique(np.stack((directions, frames), axis=1), axis=0)) == len(directions)
            == expected_directions * len(reported["start_frames"]),
            "Physical gradient case cross-product lacks a direction or frame")
    require(sorted(np.unique(frames).tolist()) == sorted(reported["start_frames"]), "Probe frames differ")
    states, commands = raw["states_center_repeat_plus_minus"], raw["issued_command"]
    require(states.shape == (3, len(frames), 4, 134) and commands.shape == (8, len(frames), 4, 64),
            "Physical response tensor shapes disagree with the reported cases")
    rotation = state_object_rotation(states)
    actual_rot = pose_rotation_vectors(rotation[:, :, 3], rotation[:, :, 2], np, Rotation) / (2 * epsilon)
    repeat_rot = pose_rotation_vectors(rotation[:, :, 0], rotation[:, :, 1], np, Rotation)
    actual_pos = (states[:, :, 2, 116:119] - states[:, :, 3, 116:119]) / (2 * epsilon)
    repeat_pos = states[:, :, 1, 116:119] - states[:, :, 0, 116:119]
    actual_finger = (states[:, :, 2, :40] - states[:, :, 3, :40]) / (2 * epsilon)
    repeat_finger = states[:, :, 1, :40] - states[:, :, 0, :40]
    checks = ((actual_pos, raw["physical_derivative"][..., 104:107], 1e-6),
              (actual_rot, raw["physical_derivative"][..., 107:110], 2e-5),
              (repeat_pos, raw["physical_repeat_noise"][..., 104:107], 1e-6),
              (repeat_rot, raw["physical_repeat_noise"][..., 107:110], 2e-6))
    residuals = []
    for independent, saved, tolerance in checks:
        remainder = float(np.nanmax(np.abs(independent - saved)))
        require(remainder <= tolerance, f"Saved derivative differs from raw physical branch states by {remainder}")
        residuals.append(remainder)

    plus = commands[:, :, 2] - commands[:, :, 0]
    minus = commands[:, :, 3] - commands[:, :, 0]
    difference = np.linalg.norm(plus - minus, axis=-1)
    first_excited = difference[0] > 1e-6
    local_symmetry = np.linalg.norm(plus + minus, axis=-1) <= .25 * difference + 1e-5
    local = raw.get("raw_per_tick")
    reconstructed = {}
    clock_counts = None
    if local is not None:
        require(raw["lane_order"] == ("center", "repeat", "plus", "minus"), "Physical branch order differs")
        require(raw["physical_flag_order"] == ("full", "terminal", "overflow", "command_infeasible", "numerical_failure"),
                "Physical validity evidence layout differs")
        elapsed = local["elapsed_seconds"]
        physical = local["physical_flags"]
        complete = np.isfinite(elapsed) & (np.abs(elapsed - DT) <= 2e-5)
        require(np.array_equal(complete, physical[..., 0]), "Full-step flags differ from measured branch clocks")
        clock_counts = dict(raw_probe_transitions=int(complete.sum()), raw_probe_solver_substeps=int(np.sum(np.maximum(
            np.round(np.nan_to_num(elapsed / PHYSICS_DT, nan=0., posinf=0., neginf=0.)), 0.))))
        require(clock_counts["raw_probe_transitions"] <= reported["physical_transitions"]
                and clock_counts["raw_probe_solver_substeps"] <= reported["physical_solver_substeps"],
                "Raw branch clocks exceed campaign probe accounting")
        if elapsed.size == reported["attempted_physical_transitions"]:
            require(clock_counts["raw_probe_transitions"] == reported["physical_transitions"]
                    and clock_counts["raw_probe_solver_substeps"] == reported["physical_solver_substeps"],
                    "Reported probe accounting differs from complete raw clocks")
        contact = local["contact_region_active"]
        branch = local["controller_signature"]
        reconstructed = {
            "valid": (complete & ~physical[..., 1:].any(axis=-1)).all(axis=-1),
            "controller_modes": (branch == branch[:, :, :1]).all(axis=(2, 3)) & local_symmetry,
            "contact_modes": (contact == contact[:, :, :1]).all(axis=(2, 3)),
        }

    out = {}
    for i, horizon in enumerate((1, 4, 8)):
        flag = raw["eligibility"][str(horizon)]
        expected = reported["horizons"][str(horizon)]
        require(np.array_equal(first_excited, flag["excited"]), "Issued controls disagree with excitation flag")
        require(not np.any(flag["controller_modes"] & ~local_symmetry[:horizon].all(axis=0)),
                "An asymmetric issued-control probe was given a smooth controller flag")
        for name, per_tick in reconstructed.items():
            require(np.array_equal(per_tick[:horizon].all(axis=0), flag[name]),
                    f"{name} flag differs from per-tick branch evidence at horizon {horizon}")
        eligible = np.stack(tuple(flag.values())).all(axis=0)

        def summarize(selection, named_receipt):
            row = overall_gradient_counts(flag, selection)
            for name, value in row.items():
                require(value == named_receipt[name], f"Response denominator {name} differs")
            for name, physical, noise, prediction, floor in (
                    ("object_position", actual_pos, repeat_pos, slice(0, 3), .00005),
                    ("object_rotation", actual_rot, repeat_rot, slice(3, 6), np.deg2rad(.05))):
                row[name] = response_metrics(raw["model_derivative"][i, :, prediction], physical[i], noise[i],
                                             eligible & selection, floor, epsilon, np)
                for key, value in row[name].items():
                    close_number(value, named_receipt[name][key], f"{horizon}/{name}/{key}", tolerance=2e-4)
            return row

        overall = summarize(np.ones(len(directions), dtype=bool), expected["overall"])
        require(len(expected["axes"]) == expected_directions, "Gradient direction receipts are incomplete")
        for index, identified in enumerate(expected["axes"]):
            require(identified["axis"] == (index if index < 52 else None), "Gradient direction order differs")
            summarize(directions == index, identified)
        left = (directions < 20) | ((40 <= directions) & (directions < 43)) | ((46 <= directions) & (directions < 49))
        opposite_model = np.where(left[:, None], raw["model_derivative"][i, :, 26:46],
                                  raw["model_derivative"][i, :, 6:26])
        opposite_actual = np.where(left[:, None], actual_finger[i, :, 20:40], actual_finger[i, :, :20])
        opposite_repeat = np.where(left[:, None], repeat_finger[i, :, 20:40], repeat_finger[i, :, :20])
        opposite = response_metrics(opposite_model, opposite_actual, opposite_repeat,
                                    eligible & (directions < 52), .0001, epsilon, np)
        for key, value in opposite.items():
            close_number(value, expected["opposite_hand_finger_response"][key], f"{horizon}/opposite/{key}")
        mixed = summarize(directions >= 52, expected["mixed_axes"])
        passed = all(overall[name]["compared"] >= thresholds["minimum_responses"]
                     and not overall[name]["nonfinite_model_response"]
                     and overall[name]["direction_agreement"] >= thresholds["direction_agreement"]
                     and overall[name]["cosine_median"] >= thresholds["cosine_median"]
                     for name in ("object_position", "object_rotation"))
        require(passed == expected["pass"], f"Physical gradient status differs at horizon {horizon}")
        out[str(horizon)] = dict(passed=passed, overall=overall, opposite_hand=opposite, mixed=mixed)
    return dict(horizons=out, raw_max_differences=dict(zip(
        ("position_derivative", "rotation_derivative", "position_repeat", "rotation_repeat"), residuals, strict=True)),
        raw_clock_counts=clock_counts, eligibility_reconstructed=bool(reconstructed),
        provenance_limit=("autodiff and solver branch signatures are trainer-recorded"
                          if reconstructed else "autodiff and aggregate branch eligibility are trainer-provided"))


def qualification_review(artifacts, stage):
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation

    torch.set_num_threads(1)
    receipt = read_json(artifacts / f"{stage}_qualification.json")
    prediction = torch_arrays(torch.load(artifacts / f"{stage}_predictions.pt", map_location="cpu", weights_only=True))
    gradients = torch_arrays(torch.load(artifacts / f"{stage}_gradients.pt", map_location="cpu", weights_only=True))
    prediction_check = prediction_evidence(prediction, receipt["prediction"], np, Rotation)
    gradient_check = gradient_evidence(gradients, receipt["gradient"], np, Rotation)
    passing = [h for h in (1, 4, 8)
               if prediction_check[str(h)]["passed"] and gradient_check["horizons"][str(h)]["passed"]]
    chosen = max(passing, default=None)
    require(chosen == receipt["qualified_horizon"] and passing == receipt["passing_horizons"]
            and receipt["status"] == ("PASS" if passing else "FAIL"), "Qualification horizon differs")
    files = {f"{stage}_{name}": digest(artifacts / f"{stage}_{name}") for name in (
        "qualification.json", "predictions.pt", "gradients.pt")}
    return dict(qualified_horizon=chosen, passing_horizons=passing, prediction=prediction_check, gradient=gradient_check,
                input_sha256=files)

def checkpoint_modules(directory, name, torch):
    checkpoint = directory / name
    receipt = read_json(checkpoint.with_suffix(".json"))
    computed_hash = digest(checkpoint)
    require(receipt["checkpoint_sha256"] == computed_hash, f"{name} checksum differs")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    require(payload["task_id"] == "bimanual_hoi_s0_cube1_supermimic_v1e", f"{name} task differs")
    return payload["modules"], computed_hash


def checkpoint_state_changes(before, after, torch):
    require(before.keys() == after.keys(), "Module set differs between checkpoint phases")
    rows = {}
    for module, original in before.items():
        final = after[module]
        require(original.keys() == final.keys(), f"{module} parameter schema changed")
        changes = [float((final[name] - value).abs().max())
                   for name, value in original.items() if value.is_floating_point()
                   and not torch.equal(final[name], value)]
        rows[module] = dict(maximum_tensor_difference=max(changes, default=0.), changed_float_tensors=len(changes))
    return rows


def campaign_review(directory):
    import torch

    torch.set_num_threads(1)
    manifest = read_json(directory / "manifest.json")
    identity = manifest["identity"]
    source = read_json(directory / "summary.json")
    accounting = source["accounting"]
    horizon = source["qualification"]["qualified_horizon"]
    require(identity["reference_sha256"] == REFERENCE_DIGEST and identity["teacher_sha256"] == PPO_DIGEST,
            "Campaign reference or warm-start lineage differs")
    require(identity["training_gravity"] == 1. and identity["control_substeps"] == 10
            and all(isclose(x, y, abs_tol=1e-6) for x, y in zip(identity["physics_context"][:3], (0., 0., -9.81))),
            "Campaign recorded incompatible physical gravity or sample rate")
    metrics = directory / "metrics.jsonl"
    if metrics.is_file():
        with metrics.open(encoding="utf-8") as stream:
            logs = [json.loads(line) for line in stream if line.strip()]
    else:
        paired = read_json(directory / "paired_training.json")
        require(horizon is None and not source["actor_started"] and accounting["actor_updates"] == 0
                and paired["paired_fit_updates"] > 0,
                "Missing per-update log outside a WM-only paired campaign")
        logs = []
    actor_logs = [row for row in logs if row["phase"] == "actor_critic"]
    require(bool(actor_logs) == source["actor_started"], "Actor update claim disagrees with optimizer log")
    if not manifest.get("restored_checkpoint_sha256"):
        require(len(actor_logs) == accounting["actor_updates"], "Actor accounting disagrees with optimizer log")
    require(horizon is not None or (not actor_logs and source["selected_policy"] == "warm_start"
                                    and source["status"] == "PARTIAL"),
            "Failed dynamics qualification was promoted to actor training or pass")
    require(all(isfinite(row["actor_gradient"]) and row["actor_gradient"] > 0
                and isfinite(row["critic_gradient"]) and row["critic_gradient"] > 0 for row in actor_logs),
            "An actor or critic update lacks a finite positive gradient witness")
    for stage in source["training_progress"]:
        for burst in stage["watchdog"]:
            all_changes = burst["changes"]
            for changes in all_changes if isinstance(all_changes, list) else [all_changes]:
                require(changes["wm_frozen_during_actor_updates"] and changes["actor_maximum_parameter_change"] > 0
                        and changes["critic_maximum_parameter_change"] > 0,
                        "Actor burst lacks frozen-WM gradient evidence")
    initial, initial_hash = checkpoint_modules(directory, "model_wm.pt", torch)
    selected, selected_hash = checkpoint_modules(directory, Path(source["checkpoint"]).name, torch)
    selected_changes = checkpoint_state_changes(initial, selected, torch)
    warm = source["selected_policy"] == "warm_start"
    if warm:
        require(selected_changes["actor"]["changed_float_tensors"] == 0,
                "Selected warm-start checkpoint has a different actor")
    else:
        require(source["status"] == "E4_E5_CANDIDATE" and bool(actor_logs),
                "A trained selection lacks provisional candidate evidence")
        for module in ("actor", "critic"):
            require(selected_changes[module]["maximum_tensor_difference"] > 0, f"Selected {module} did not change")
    return dict(qualified_horizon=horizon, status=source["status"], reason=source["reason"],
                selected_policy=source["selected_policy"], actor_updates_observed=len(actor_logs),
                per_update_log_present=metrics.is_file(),
                physical_transitions=accounting["initial_physical_transitions"],
                physical_substeps=accounting["physical_solver_substeps"],
                warm_start_sha256=initial_hash, selected_checkpoint_sha256=selected_hash,
                selected_module_changes=selected_changes)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--teacher", type=Path, default=TEACHER)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--actor-checkpoint", type=Path)
    parser.add_argument("--physical-evaluation", type=Path)
    parser.add_argument("--campaign-artifacts", type=Path)
    parser.add_argument("--qualification-artifacts", type=Path)
    parser.add_argument("--qualification-stage", default="initial")
    args = parser.parse_args()
    result = {"archive": archive_review(args.library, args.teacher)}
    if args.native or args.actor_checkpoint is not None:
        result["native"] = native_review(args.library, args.teacher, args.actor_checkpoint)
    if args.physical_evaluation is not None:
        result["physical_evaluation"] = physical_evaluation(args.physical_evaluation, args.library, result["archive"])
    if args.qualification_artifacts is not None:
        result["qualification"] = qualification_review(args.qualification_artifacts, args.qualification_stage)
    if args.campaign_artifacts is not None:
        result["campaign"] = campaign_review(args.campaign_artifacts)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
