"""Physical state, controller, and collision test fixtures."""

import numpy as np
from scipy.spatial.transform import Rotation

from .criteria import CONTROL_DT, DT, LIMITS, SUBSTEPS, result


def angle_deg(a, b):
    a, b = np.broadcast_arrays(a, b)
    a = Rotation.from_quat(a.reshape(-1, 4))
    b = Rotation.from_quat(b.reshape(-1, 4))
    return np.rad2deg((a.inv() * b).magnitude())


def pose_error(a, b):
    return (
        float(np.max(np.linalg.norm(a[..., :3] - b[..., :3], axis=-1))),
        float(np.max(angle_deg(a[..., 3:], b[..., 3:]))),
    )


def set_moment(physics, moment):
    body = physics.layout.cube_body_id
    if isinstance(physics.data, (tuple, list)):
        physics.data[0].xfrc_applied[body, 3:] = moment
    else:
        import torch
        import warp as wp

        field = wp.to_torch(physics.data.xfrc_applied)
        field[0, body, 3:] = torch.as_tensor(moment, device=field.device, dtype=field.dtype)
        wp.synchronize_device(physics.device)


def fall(physics):
    physics.reset()
    initial = physics.read_state()
    trace = []
    free_contacts = 0
    for _ in range(5):
        trace.append(physics.step_control(capture_substeps=True))
        free_contacts += sum(len(env[0]) for env in physics.read_contacts().substeps)
    final = trace[-1]
    g = np.array([0.0, 0.0, -9.81])
    horizon = 5 * CONTROL_DT
    position_delta = final.cube_pose[0, :3] - initial.cube_pose[0, :3]
    position_error = float(np.linalg.norm(position_delta - 0.5 * g * horizon**2))
    discrete_error = float(np.linalg.norm(position_delta - 0.5 * g * horizon * (horizon + DT)))
    speed_error = float(np.linalg.norm(final.cube_twist[0, :3] - g * horizon))
    rotation_error = float(angle_deg(initial.cube_pose[0, 3:], final.cube_pose[0, 3:])[0])
    contacts = 0
    torque_errors = {}
    for axis in (0, 2):
        physics.reset()
        moment = np.zeros(3)
        moment[axis] = 0.0002
        try:
            set_moment(physics, moment)
            for _ in range(5):
                spun = physics.step_control()
                contacts += sum(len(env[0]) for env in physics.read_contacts().substeps)
        finally:
            set_moment(physics, [0, 0, 0])
        torque_expected = horizon * moment / physics.model.body_inertia[physics.layout.cube_body_id]
        torque_errors[str(axis)] = float(
            np.linalg.norm(spun.cube_twist[0, 3:] - torque_expected) / np.linalg.norm(torque_expected)
        )
    limits = LIMITS["A03"]
    checks = {
        "gravity_direction": position_delta[2] < 0 and final.cube_twist[0, 2] < 0,
        "analytic_displacement": position_error <= limits["position_m"],
        "discrete_displacement": discrete_error <= limits["position_m"],
        "speed": speed_error <= limits["speed_mps"],
        "rotation": rotation_error <= limits["angle_deg"],
        "no_free_fall_contacts": free_contacts == 0,
        "known_external_moment": max(torque_errors.values()) <= limits["torque_relative_velocity"],
        "no_torque_fixture_contacts": contacts == 0,
    }
    evidence = dict(position_error_m=position_error, discrete_error_m=discrete_error,
                    speed_error_mps=speed_error, rotation_deg=rotation_error,
                    torque_relative_error=torque_errors, displacement_m=position_delta.tolist(),
                    free_fall_contacts=free_contacts, torque_fixture_contacts=contacts,
                    final_velocity_mps=final.cube_twist[0, :3].tolist())
    return result("A03", checks, evidence), trace


def joint_control(physics):
    if physics.num_envs != 41:
        raise ValueError("Control fixture uses 40 independent channels plus a baseline world")
    layout = physics.layout
    limits = LIMITS["A05"]
    evidence = []
    requests_correct = True
    limit_excess = torque_excess = 0.
    differential = []
    for direction in (-1, 1):
        physics.reset()
        initial = physics.read_state()
        command = initial.finger_q.copy()
        ids = np.arange(40)
        command[ids, ids] += 0.09 * direction
        physics.set_finger_targets(command)
        for _ in range(8):
            state = physics.step_control(capture_substeps=True)
            for substep in physics.last_substeps:
                excess = np.maximum(substep.finger_q - layout.upper, layout.lower - substep.finger_q)
                limit_excess = max(limit_excess, float(excess.max()))
                physical_limit = np.max(np.abs(physics.model.actuator_forcerange[layout.actuator_ids]), axis=1)
                torque_excess = max(torque_excess, float((np.abs(substep.actuator_force) - physical_limit).max()))
        differential.append(state.finger_q[:40] - state.finger_q[40])
        requests_correct &= np.allclose(state.applied_finger_command, command, atol=2e-6, rtol=0)
        requests_correct &= np.allclose(state.requested_finger_command, command, atol=2e-6, rtol=0)
    for i in range(40):
        opposite = slice(20, 40) if i < 20 else slice(0, 20)
        evidence.append({
            "joint": physics.model.joint(int(layout.joint_ids[i])).name,
            "negative_rad": float(differential[0][i, i]),
            "positive_rad": float(differential[1][i, i]),
            "max_other_hand_rad": float(max(np.max(np.abs(d[i, opposite])) for d in differential)),
        })
    checks = {
        "all_40_expected_directions": all(e["negative_rad"] < -limits["direction_rad"]
                                          and e["positive_rad"] > limits["direction_rad"] for e in evidence),
        "other_hand_isolation": max(e["max_other_hand_rad"] for e in evidence) <= limits["other_side_rad"],
        "command_mapping": requests_correct,
        "finite_state": all(np.isfinite(d).all() for d in differential),
        "joint_limits": limit_excess <= limits["limit_rad"],
        "torque_limits": torque_excess <= limits["torque_nm"],
    }
    return result("A05", checks, dict(channels=evidence, joint_limit_excess_rad=limit_excess,
                                     torque_limit_excess_nm=torque_excess)), differential


def static_wrists(physics):
    physics.reset()
    initial = physics.read_state()
    max_position = max_angle = max_linear = max_angular = 0.
    for i in range(50):
        physics.set_finger_targets(initial.finger_q + 0.05 * np.sin(2 * np.pi * i / 25.))
        state = physics.step_control(capture_substeps=True)
        for substep in physics.last_substeps:
            p, r = pose_error(substep.wrist_pose, initial.wrist_pose)
            max_position, max_angle = max(max_position, p), max(max_angle, r)
            max_linear = max(max_linear, float(np.linalg.norm(substep.wrist_twist[..., :3], axis=-1).max()))
            max_angular = max(max_angular, float(np.linalg.norm(substep.wrist_twist[..., 3:], axis=-1).max()))
    limits = LIMITS["A06"]
    return result("A06", dict(position=max_position <= limits["position_m"], angle=max_angle <= limits["angle_deg"],
                              linear=max_linear <= limits["linear_mps"], angular=max_angular <= limits["angular_radps"],
                              finite=np.isfinite(state.finger_q).all()),
                  dict(position_m=max_position, angle_deg=max_angle, linear_mps=max_linear, angular_radps=max_angular))


def wrist_motion(physics, render=None):
    scenarios = {
        "left_translate": ([1, 0], [0, 0]),
        "right_translate": ([0, 1], [0, 0]),
        "left_rotate": ([0, 0], [1, 0]),
        "right_rotate": ([0, 0], [0, 1]),
        "together": ([1, 1], [1, 1]),
        "opposed": ([1, -1], [-1, 1]),
        "combined_stop_reverse": ([1, -1], [1, 1]),
        "quaternion_sign_equivalence": ([0, 0], [1, -1]),
    }
    limits = LIMITS["A07"]
    reports, traces = {}, {}
    for name, (translation, rotation) in scenarios.items():
        physics.reset()
        home = physics.read_state().wrist_pose
        no_motion = np.logical_and(np.array(translation) == 0, np.array(rotation) == 0)
        end = home.copy()
        trace = []
        maximum = np.zeros(6)
        count_ok = True
        for tick, progress in enumerate([0.2, 0.4, 0.6, 0.8, 1., 1., 0.8, 0.4, 0., 0.]):
            start = end.copy()
            end[..., 0] = home[..., 0] + np.array(translation) * 0.02 * progress
            rotation_vectors = np.array(rotation)[:, None] * np.array([0., 0., np.deg2rad(15. * progress)])
            turn = Rotation.from_rotvec(rotation_vectors)
            end[0, :, 3:] = (turn * Rotation.from_quat(home[0, :, 3:])).as_quat()
            if name == "quaternion_sign_equivalence" and tick % 2:
                end[0, :, 3:] *= -1
            physics.set_wrist_targets(end)
            before = physics.read_state().time.copy()
            state = physics.step_control(capture_substeps=True)
            count_ok &= len(physics.last_substeps) == SUBSTEPS
            count_ok &= np.all(state.physics_substeps == SUBSTEPS)
            count_ok &= np.allclose(state.time - before, CONTROL_DT, atol=2e-6, rtol=0)
            linear = (end[0, :, :3] - start[0, :, :3]) / CONTROL_DT
            old_rot, new_rot = Rotation.from_quat(start[0, :, 3:]), Rotation.from_quat(end[0, :, 3:])
            rotvec = (new_rot * old_rot.inv()).as_rotvec()
            for index, actual in enumerate(physics.last_substeps, 1):
                frac = index / SUBSTEPS
                expected = start.copy()
                expected[0, :, :3] += frac * (end[0, :, :3] - start[0, :, :3])
                expected[0, :, 3:] = (Rotation.from_rotvec(frac * rotvec) * old_rot).as_quat()
                p, r = pose_error(actual.wrist_pose, expected)
                linear_error = np.linalg.norm(actual.wrist_twist[0, :, :3] - linear, axis=-1).max()
                angular_error = np.linalg.norm(actual.wrist_twist[0, :, 3:] - rotvec / CONTROL_DT, axis=-1).max()
                still_p, still_r = pose_error(actual.wrist_pose[:, no_motion], home[:, no_motion]) if no_motion.any() else (0., 0.)
                maximum = np.maximum(maximum, [p, r, linear_error, angular_error, still_p, still_r])
                count_ok &= np.allclose(actual.time - before, index * DT, atol=2e-6, rtol=0)
                trace.append(dict(target=expected[0].tolist(), actual=actual.wrist_pose[0].tolist(),
                                  velocity=actual.wrist_twist[0].tolist(), time=float(actual.time[0])))
            if render is not None and name in {"left_translate", "right_rotate", "combined_stop_reverse"}:
                render(physics, "wrist_" + name)
        measurements = dict(zip(("position_m", "angle_deg", "linear_mps", "angular_radps",
                                 "stationary_position_m", "stationary_angle_deg"), maximum.tolist(), strict=True))
        reports[name] = dict(**measurements, substep_count_ok=bool(count_ok))
        traces[name] = trace
    checks = dict(
        substeps=all(item["substep_count_ok"] for item in reports.values()),
        translation=all(item["position_m"] <= limits["position_m"] for item in reports.values()),
        orientation=all(item["angle_deg"] <= limits["angle_deg"] for item in reports.values()),
        linear_velocity=all(item["linear_mps"] <= limits["linear_mps"] for item in reports.values()),
        angular_velocity=all(item["angular_radps"] <= limits["angular_radps"] for item in reports.values()),
        isolation=all(item["stationary_position_m"] <= limits["position_m"]
                      and item["stationary_angle_deg"] <= limits["angle_deg"] for item in reports.values()),
    )
    return result("A07", checks, dict(scenarios=reports, substep_trace=traces))
