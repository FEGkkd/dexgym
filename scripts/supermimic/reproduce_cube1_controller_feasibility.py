"""Reproduce four wrist command feasibility witnesses using archived Native traces."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


CLIP_ID = "1085186d/000165_000543"
REFERENCE_SHA256 = "c0987110aa97649ecdc5a59dc4d67eb006f15b095dacfdf31fa470f2f022ebf8"
CASES = (30500, 33500, 39500, 42500)
HAND_ORDER = ("left", "right")
DT = .02
MOUNT_OFFSET_M = np.array([[.00300066, 0., -.0285015], [.00300045, 0., -.0284983]])
MOUNT_OFFSET_XYZW = np.array([[0., 0., -8.16918e-6, 1.], [0., 0., 8.16918e-6, 1.]])
INNER_LIMITS = dict(linear_speed_m_s=.749, angular_speed_rad_s=7.999,
                    linear_acceleration_m_s2=39.9, angular_acceleration_rad_s2=259.9)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def norm(vector):
    return np.linalg.norm(vector, axis=-1)


def unit(quaternion):
    return quaternion / norm(quaternion)[..., None]


def conjugate(quaternion):
    return quaternion * np.array([-1., -1., -1., 1.])


def multiply(a, b):
    av, aw = a[..., :3], a[..., 3:]
    bv, bw = b[..., :3], b[..., 3:]
    v = aw * bv + bw * av + np.cross(av, bv)
    w = aw * bw - (av * bv).sum(axis=-1, keepdims=True)
    return unit(np.concatenate((v, w), axis=-1))


def rotation_log(quaternion):
    quaternion = np.where(quaternion[..., 3:4] < 0., -quaternion, quaternion)
    length = norm(quaternion[..., :3])
    radians = 2. * np.arctan2(length, quaternion[..., 3])
    return quaternion[..., :3] * (radians / np.maximum(length, 1e-15))[..., None]


def rotation_exp(vector):
    angle = norm(vector)
    factor = .5 * np.sinc(angle / (2. * np.pi))
    return np.concatenate((vector * factor[..., None], np.cos(.5 * angle)[..., None]), axis=-1)


def limit(vector, maximum):
    return vector * np.minimum(1., maximum / np.maximum(norm(vector), 1e-12))[..., None]


def toward(target_rate, prior_rate, speed, acceleration):
    center = limit(prior_rate, speed)
    return limit(center + limit(target_rate - center, acceleration * DT), speed)


def load_reference(library):
    manifest_path = library / "manifest.json"
    manifest = read_json(manifest_path)
    clip, = (row for row in manifest["clips"] if row["id"] == CLIP_ID)
    source_path = library / clip["robot_npz"]
    reference_hash = digest(source_path)
    if reference_hash != REFERENCE_SHA256 or clip["robot_sha256"] != reference_hash:
        raise ValueError("Unexpected reference NPZ SHA-256")
    if manifest["fps"] != 50 or manifest["time_step_ns"] != 20_000_000 or clip["frames"] != 641:
        raise ValueError("Unexpected reference timing")
    with np.load(source_path, allow_pickle=False) as archive:
        if tuple(archive["hand_order"]) != HAND_ORDER or str(archive["hand_pose_quaternion_order"]) != "wxyz":
            raise ValueError("Unexpected reference hand or quaternion order")
        mount = archive["wrist_pose_ref"].astype(np.float64)
    q = unit(mount[..., [4, 5, 6, 3]])
    cross = 2. * np.cross(q[..., :3], MOUNT_OFFSET_M)
    position = mount[..., :3] + MOUNT_OFFSET_M + q[..., 3:] * cross + np.cross(q[..., :3], cross)
    rotation = multiply(q, MOUNT_OFFSET_XYZW)
    return position, rotation, {
        "clip": CLIP_ID, "manifest": str(manifest_path), "manifest_sha256": digest(manifest_path),
        "robot_archive": str(source_path), "robot_sha256": reference_hash,
        "control_dt_s": DT, "mount_offset_m": MOUNT_OFFSET_M.tolist(),
        "mount_offset_xyzw": MOUNT_OFFSET_XYZW.tolist(),
    }


def witness(evaluations, iteration, reference_position, reference_rotation):
    folder = evaluations / f"{iteration:05d}"
    evaluation_path = folder / "evaluation.json"
    config_path = folder / "task_config.json"
    trace_path = folder / "native_full_actor.npz"
    evaluation = read_json(evaluation_path)
    config = read_json(config_path)
    failure = evaluation["full"]["failure"]
    if evaluation["backend"] != "Native MuJoCo" or config["gravity"] != 1.:
        raise ValueError(f"Unexpected evaluation contract at {iteration}")
    if evaluation["reference_sha256"] != REFERENCE_SHA256 or not failure["command_infeasible"]:
        raise ValueError(f"Expected an issued-command rejection at {iteration}")
    action = config["action"]
    target_frame = failure["frame_index"]
    with np.load(trace_path, allow_pickle=False) as trace:
        issued = trace["issued_wrist_pose"][-2:].reshape(2, 2, 7).astype(np.float64)
        issue_frames = trace["frame_index"][-2:].tolist()
        issue_times = trace["physical_time_s"][-2:].tolist()
    if issue_frames != [target_frame - 2, target_frame - 1] or not math.isclose(
        issue_times[1] - issue_times[0], DT, abs_tol=1e-9
    ):
        raise ValueError(f"Nonconsecutive controller history at {iteration}")

    previous, current = issued
    p, q = current[:, :3], unit(current[:, 3:])
    linear = (p - previous[:, :3]) / DT
    angular = rotation_log(multiply(q, conjugate(unit(previous[:, 3:])))) / DT
    goal_p, goal_q = reference_position[target_frame], reference_rotation[target_frame]
    next_linear = toward((goal_p - p) / DT, linear,
                         INNER_LIMITS["linear_speed_m_s"], INNER_LIMITS["linear_acceleration_m_s2"])
    next_angular = toward(rotation_log(multiply(goal_q, conjugate(q))) / DT, angular,
                          INNER_LIMITS["angular_speed_rad_s"], INNER_LIMITS["angular_acceleration_rad_s2"])
    candidate_p = p + DT * next_linear
    candidate_q = multiply(rotation_exp(DT * next_angular), q)
    values = dict(
        translation_residual_mm=1000. * norm(candidate_p - goal_p),
        rotation_residual_deg=np.rad2deg(norm(rotation_log(multiply(goal_q, conjugate(candidate_q))))),
        linear_speed_m_s=norm(next_linear),
        angular_speed_rad_s=norm(next_angular),
        linear_acceleration_m_s2=norm(next_linear - linear) / DT,
        angular_acceleration_rad_s2=norm(next_angular - angular) / DT,
    )
    bounds = dict(
        translation_residual_mm=1000. * action["translation_m"],
        rotation_residual_deg=math.degrees(action["rotation_rad"]),
        linear_speed_m_s=action["linear_speed"], angular_speed_rad_s=action["angular_speed"],
        linear_acceleration_m_s2=action["linear_acceleration"], angular_acceleration_rad_s2=action["angular_acceleration"],
    )
    hands = {}
    for index, name in enumerate(HAND_ORDER):
        measured = {key: float(value[index]) for key, value in values.items()}
        slack = {key: bounds[key] - value for key, value in measured.items()}
        if not all(value > 0. for value in slack.values()):
            raise ValueError(f"Nonpositive command slack at {iteration}, {name}: {slack}")
        hands[name] = dict(
            previous_two_issued_pose_xyz_xyzw=issued[:, index].tolist(),
            previous_issue_linear_velocity_m_s=linear[index].tolist(),
            previous_issue_angular_velocity_rad_s=angular[index].tolist(),
            reference_goal_pose_xyz_xyzw=np.concatenate((goal_p[index], goal_q[index])).tolist(),
            candidate_pose_xyz_xyzw=np.concatenate((candidate_p[index], candidate_q[index])).tolist(),
            candidate_linear_velocity_m_s=next_linear[index].tolist(),
            candidate_angular_velocity_rad_s=next_angular[index].tolist(),
            measurements=measured, positive_slack=slack,
        )
    return dict(
        iteration=iteration, rejected_target_frame=target_frame, rejection=failure["exception"],
        previous_issued_frames=issue_frames, previous_issue_times_s=issue_times,
        successful_intervals_before_rejection=evaluation["full"]["observed_control_intervals"],
        trace=str(trace_path), trace_sha256=digest(trace_path),
        evaluation_sha256=digest(evaluation_path), task_config_sha256=digest(config_path),
        controller_bounds=bounds, strictly_feasible_both_wrists=True, hands=hands,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    position, rotation, reference = load_reference(args.library)
    evidence = dict(
        schema_version=1, reference=reference,
        method=("Reconstruct the prior linear and world-frame angular command velocities from the last two "
                "issued poses. Rate-limit each velocity toward the next reference palm goal, using the inner "
                "limits. Integrate over one control interval and verify strictly positive slack on both wrists "
                "against each checkpoint's logged constraints."),
        scope=("Single-step kinematic witnesses on stored issued-command histories. Subsequent-step feasibility, "
               "contact dynamics and patched policy behavior require paired physical replay."),
        inner_witness_limits=INNER_LIMITS,
        cases=[witness(args.evaluations, iteration, position, rotation) for iteration in CASES],
    )
    args.output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
