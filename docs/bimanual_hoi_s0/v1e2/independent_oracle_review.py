"""CPU audit of V1-E.2 Oracle artifacts using NumPy/SciPy, independent of DexGym."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


HORIZONS = (1, 2, 4, 8)
BINS = (1, 2, 5, 10)
LIMITS = {1: (.5, .5), 4: (2., 2.)}
DT = .002
TICKS = 10
FIELDS = dict(before=(10, 18), after=(10, 18), hand=(10, 2, 6), other=(10, 6),
              gravity=(3,), valid=(10,), dt_s=(10,), time_before_s=(10,), episode_id=(), step_id=())
# Reproduce the measured report, allowing differences from its FP32 recurrence.
ERROR_TOLERANCES = {"position_mm": .003, "rotation_deg": .003,
                    "linear_velocity_mps": .0001, "angular_velocity_radps": .0005}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_cpu(path, *, numpy_allowed=False):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return dict(archive)
    import torch

    return torch.load(path, map_location="cpu", weights_only=not numpy_allowed)


def records(path):
    data = load_cpu(path)
    if not isinstance(data, dict):
        require(bool(data), "No archived control blocks")
        require(all(block.keys() == data[0].keys() for block in data), "Mixed control schemas")
        data = {key: np.concatenate([np.asarray(block[key]) for block in data]) for key in data[0]}
    data = {key: np.asarray(value) for key, value in data.items()}
    n = len(data["before"])
    for key, shape in FIELDS.items():
        require(data[key].shape == (n, *shape), f"Invalid {key} shape: {data[key].shape}")
    require(data["valid"].dtype == bool, "Expected Boolean physical validity tensor")
    require(all(data[key].dtype.kind in "iu" for key in ("episode_id", "step_id")), "Noninteger physical IDs")
    return data


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return dict(count=0, rms=None, p50=None, p95=None, max=None)
    require(np.isfinite(values).all(), "Nonfinite diagnostic values")
    return dict(count=values.size, rms=float(np.sqrt(np.mean(values ** 2))),
                p50=float(np.quantile(values, .5)), p95=float(np.quantile(values, .95)), max=float(values.max()))


def link_controls(data):
    keys = list(zip(data["episode_id"].tolist(), data["step_id"].tolist()))
    lookup = {key: row for row, key in enumerate(keys)}
    require(len(keys) == len(lookup), "Repeated physical episode/step IDs")
    successors = np.array([lookup.get((episode, step + 1), -1) for episode, step in keys])
    valid = data["valid"].all(axis=1)
    for key in ("before", "after", "hand", "other", "gravity", "dt_s", "time_before_s"):
        valid &= np.isfinite(data[key]).reshape(len(keys), -1).all(axis=1)
    clock = data["time_before_s"]
    dt = data["dt_s"]
    slack = 2e-6 + 2 * np.finfo(clock.dtype).eps * np.abs(clock).max(axis=1)
    valid &= (np.abs(dt - DT) < 1e-6).all(axis=1)
    valid &= (np.abs(np.diff(clock, axis=1) - dt[:, :-1]) <= slack[:, None]).all(axis=1)
    valid &= np.abs(data["after"][:, :-1] - data["before"][:, 1:]).max(axis=(1, 2)) < 1e-4
    candidates = np.maximum(successors, 0)
    continuous_state = np.abs(data["after"][:, -1] - data["before"][candidates, 0]).max(axis=-1) < 1e-4
    continuous_time = np.abs(clock[candidates, 0] - clock[:, -1] - dt[:, -1]) <= slack
    connected = (successors >= 0) & valid & valid[candidates] & continuous_state & continuous_time
    return valid, np.where(connected, successors, -1), lookup


def mode_masks(data, next_row):
    hand = data["hand"].astype(np.float64)
    force, torque = hand[..., :3], hand[..., 3:]
    magnitude = np.linalg.norm(force, axis=-1)
    loaded = magnitude > .05
    contact = loaded.any(axis=-1)
    no_load = ((magnitude < 1e-4).all(axis=(1, 2))
               & (np.linalg.norm(torque, axis=-1) < 1e-6).all(axis=(1, 2))
               & (np.abs(data["other"]).max(axis=(1, 2)) < 1e-5))
    speed = np.linalg.norm(data["before"][..., 12:15], axis=-1).max(axis=1)
    spin = np.linalg.norm(data["before"][..., 15:18], axis=-1).max(axis=1)
    opposite = np.einsum("...i,...i->...", force[..., 0, :], force[..., 1, :]) < -.5 * magnitude.prod(axis=-1)
    counterbalanced = np.linalg.norm(force.sum(axis=2), axis=-1) <= .35 * magnitude.sum(axis=-1)
    couple = loaded.all(axis=-1) & opposite & counterbalanced & (np.linalg.norm(torque.sum(axis=2), axis=-1) > .001)
    left, right = loaded.any(axis=1).T
    change = np.diff(contact.astype(np.int8), axis=1)
    masks = dict(free_fall=no_load & (np.linalg.norm(data["gravity"], axis=-1) > 1),
                 free_rotation=no_load & (spin > 1),
                 static_support=contact.all(axis=1) & (speed < .05) & (spin < 1),
                 left_push=left & ~right, right_push=right & ~left,
                 both_hands=loaded.all(axis=-1).any(axis=1), force_couple=couple.any(axis=1),
                 establishment=(change == 1).any(axis=1), release=(change == -1).any(axis=1))
    origin = np.flatnonzero(next_row >= 0)
    target = next_row[origin]
    masks["establishment"][target] |= ~contact[origin, -1] & contact[target, 0]
    masks["release"][target] |= contact[origin, -1] & ~contact[target, 0]
    slip = data.get("contact_tangent_speed_mps")
    masks["sliding"] = (contact & (slip.reshape(*contact.shape, -1).max(axis=-1) > .01)).any(axis=-1) if slip is not None else np.zeros(len(hand), dtype=bool)
    for name, derived in masks.items():
        supplied = data.get("mode_" + name)
        require(supplied is None or (supplied.dtype == bool and np.array_equal(supplied, derived)),
                f"Externally supplied mode {name} differs from the independent measurement")
    return masks


def multiply(matrix, vector):
    return np.einsum("...ij,...j->...i", matrix, vector)


def skew(vectors):
    return np.cross(vectors[..., None, :], np.eye(3)).swapaxes(-1, -2)


def compiled_cube(asset, model_file=None):
    require(asset["integrator"] in ("mjINT_IMPLICIT", "mjINT_IMPLICITFAST"), "Unsupported integrator")
    require(float(asset["timestep"]) == DT, "Unsupported timestep")
    for zero in ("com_body", "damping", "armature", "frictionloss", "stiffness", "fluid_density", "fluid_viscosity"):
        require(not np.any(asset[zero]), f"Independent dense recurrence targets the centered undamped Cube1: {zero}")
    quaternion = np.asarray(asset["inertial_quat_wxyz"], dtype=np.float64)
    axes = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
    mass = float(asset["mass"])
    principal = np.asarray(asset["principal_inertia"], dtype=np.float64)
    require(mass > 0 and np.all(principal > 0), "Nonpositive compiled mass or inertia")
    geometry_ids = None
    if model_file is not None:
        import mujoco

        loader = mujoco.MjModel.from_binary_path if model_file.suffix.lower() == ".mjb" else mujoco.MjModel.from_xml_path
        model = loader(str(model_file))
        body = model.body(asset["name"]).id
        joint = int(model.body_jntadr[body])
        first_dof = int(model.jnt_dofadr[joint])
        dofs = slice(first_dof, first_dof + 6)
        compiled = dict(mass=model.body_mass[body], principal_inertia=model.body_inertia[body],
                        inertial_quat_wxyz=model.body_iquat[body], com_body=model.body_ipos[body],
                        gravity=model.opt.gravity, damping=model.dof_damping[dofs],
                        timestep=model.opt.timestep, gravcomp=model.body_gravcomp[body],
                        armature=model.dof_armature[dofs], frictionloss=model.dof_frictionloss[dofs],
                        stiffness=model.jnt_stiffness[joint], fluid_density=model.opt.density,
                        fluid_viscosity=model.opt.viscosity)
        for key, value in compiled.items():
            require(np.allclose(asset[key], value, atol=1e-12, rtol=1e-10), f"Compiled asset mismatch: {key}")
        integrator = mujoco.mjtIntegrator(int(model.opt.integrator)).name
        require(integrator == asset["integrator"], "Compiled integrator mismatch")
        geometry_ids = np.flatnonzero(model.geom_bodyid == body)
    return mass, axes @ np.diag(principal) @ axes.T, geometry_ids


def pose(state):
    return state[..., :3], state[..., 3:12].reshape(*state.shape[:-1], 3, 3), state[..., 12:15], state[..., 15:18]


def dense_advance(state, wrench, gravity, mass, inertia, gravcomp):
    if not len(state):
        return state
    position, rotation, velocity, spin_world = pose(state)
    spin = multiply(rotation.swapaxes(-1, -2), spin_world)
    angular_momentum = multiply(inertia, spin)
    gyroscopic = np.cross(spin, angular_momentum)
    derivative = skew(spin) @ inertia - skew(angular_momentum)
    local_torque = multiply(rotation.swapaxes(-1, -2), wrench[..., 3:])
    spin += np.linalg.solve(inertia + DT * derivative, (DT * (local_torque - gyroscopic))[..., None])[..., 0]
    inc = Rotation.from_rotvec((DT * spin).reshape(-1, 3)).as_matrix().reshape(rotation.shape)
    rotation = rotation @ inc
    velocity = velocity + DT * (wrench[..., :3] / mass + (1. - gravcomp) * gravity)
    position = position + DT * velocity
    return np.concatenate((position, rotation.reshape(*state.shape[:-1], 9), velocity, multiply(rotation, spin)), axis=-1)


def momenta(state, mass, inertia):
    _, rotation, velocity, spin_world = pose(state)
    return mass * velocity, multiply(rotation @ inertia @ rotation.swapaxes(-1, -2), spin_world)


def pose_errors(predicted, observed):
    position, rotation, velocity, spin = pose(predicted)
    true_position, true_rotation, true_velocity, true_spin = pose(observed)
    relative = rotation.swapaxes(-1, -2) @ true_rotation
    if len(relative):
        angle = Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude().reshape(relative.shape[:-2])
    else:
        angle = np.zeros(relative.shape[:-2])
    return dict(position_mm=1000 * np.linalg.norm(position - true_position, axis=-1),
                rotation_deg=np.rad2deg(angle), linear_velocity_mps=np.linalg.norm(velocity - true_velocity, axis=-1),
                angular_velocity_radps=np.linalg.norm(spin - true_spin, axis=-1))


def closure(data, valid, mass, inertia, gravcomp, modes):
    before, after = (data[name][valid].astype(np.float64) for name in ("before", "after"))
    applied = data["hand"][valid].astype(np.float64).sum(axis=-2) + data["other"][valid]
    gravity = data["gravity"][valid, None].astype(np.float64)
    initial_p, initial_l = momenta(before, mass, inertia)
    final_p, final_l = momenta(after, mass, inertia)
    predicted = dense_advance(before, applied, gravity, mass, inertia, gravcomp)
    model_p, model_l = momenta(predicted, mass, inertia)
    vectors = dict(raw_linear_impulse_residual_ns=final_p - initial_p - DT * (applied[..., :3] + mass * (1 - gravcomp) * gravity),
                   raw_angular_impulse_residual_nms=final_l - initial_l - DT * applied[..., 3:],
                   discrete_linear_momentum_error_ns=final_p - model_p,
                   discrete_angular_momentum_error_nms=final_l - model_l)
    values = {name: np.linalg.norm(value, axis=-1) for name, value in vectors.items()} | pose_errors(predicted, after)
    return ({name: stats(value) for name, value in values.items()},
            {mode: {name: stats(value[mask[valid]]) for name, value in values.items()} for mode, mask in modes.items()})


def add_horizons(data, valid, successors, modes, mass, inertia, gravcomp):
    paths = {1: np.flatnonzero(valid)[:, None]}
    for horizon in range(2, max(HORIZONS) + 1):
        prior = paths[horizon - 1]
        continuation = successors[prior[:, -1]]
        use = continuation >= 0
        paths[horizon] = np.column_stack((prior[use], continuation[use]))
    net = data["hand"].astype(np.float64).sum(axis=2) + data["other"]
    results = {}
    for bins in BINS:
        span = TICKS // bins
        loads = net.reshape(len(valid), bins, span, 6).mean(axis=2)
        rows = {}
        # Run each window separately by horizon. Only its first measured state seeds the recurrence.
        for horizon in HORIZONS:
            path = paths[horizon]
            prediction = data["before"][path[:, 0], 0].astype(np.float64)
            for rows_at_time in path.T:
                gravity = data["gravity"][rows_at_time]
                for forces in loads[rows_at_time].transpose(1, 0, 2):
                    for _ in range(span):
                        prediction = dense_advance(prediction, forces, gravity, mass, inertia, gravcomp)
            errors = pose_errors(prediction, data["after"][path[:, -1], -1])
            episode = data["episode_id"][path[:, 0]]
            rows[str(horizon)] = dict(windows=len(path), distinct_episodes=len(np.unique(episode)),
                                      distinct_episodes_by_start_mode={
                                          mode: len(np.unique(episode[select[path[:, 0]]])) for mode, select in modes.items()},
                                      errors={name: stats(value) for name, value in errors.items()},
                                      by_start_mode={
                                          mode: {name: stats(errors[name][select[path[:, 0]]])
                                                 for name in ("position_mm", "rotation_deg")}
                                          for mode, select in modes.items()})
        numeric = all(rows[str(h)]["windows"]
                      and rows[str(h)]["errors"]["position_mm"]["p95"] <= position
                      and rows[str(h)]["errors"]["rotation_deg"]["p95"] <= rotation
                      for h, (position, rotation) in LIMITS.items())
        results[str(bins)] = dict(horizons=rows, numeric_gate=bool(numeric))
    return results, [h for h in HORIZONS if not len(paths[h])]


def compare_stats(expected, measured, name, tolerance):
    require(expected["count"] == measured["count"], f"{name} denominator differs")
    for field in ("rms", "p50", "p95", "max"):
        left, right = expected[field], measured[field]
        same = left == right if left is None or right is None else abs(left - right) <= tolerance + 1e-6 * abs(left)
        require(same, f"{name} {field} differs: reported {left}, independent {right}")


def compare_report(report, actual):
    for key in ("total_controls", "valid_controls", "raw_substeps", "mode_control_counts", "missing_modes",
                "missing_horizons", "full_resolution_gate", "numeric_gate", "status", "chosen_k"):
        require(report[key] == actual[key], f"Report {key} differs: {report[key]} / {actual[key]}")
    for name, measured in actual["substep_momentum_closure"].items():
        tolerance = ERROR_TOLERANCES.get(name, 3e-6 if name.endswith("_ns") else 2e-7)
        compare_stats(report["substep_momentum_closure"][name], measured, name, tolerance)
    for resolution, result in actual["resolutions"].items():
        reported = report["resolutions"][resolution]
        require(reported["numeric_gate"] == result["numeric_gate"], f"K={resolution} numerical gate differs")
        for horizon, value in result["horizons"].items():
            prefix = f"K={resolution} H={horizon}"
            original = reported["horizons"][horizon]
            require(original["windows"] == value["windows"], f"{prefix} window denominator differs")
            for name, measured in value["errors"].items():
                compare_stats(original["errors"][name], measured, f"{prefix} {name}", ERROR_TOLERANCES[name])
            for mode, metrics in value["by_start_mode"].items():
                for name, measured in metrics.items():
                    compare_stats(original["by_start_mode"][mode][name], measured, f"{prefix} {mode} {name}", ERROR_TOLERANCES[name])


def wrench_on_object(frame, local, point, center, object_is_second):
    sign = 2 * np.asarray(object_is_second, dtype=np.float64) - 1
    force = multiply(frame.swapaxes(-1, -2), local[..., :3]) * sign[..., None]
    direct = multiply(frame.swapaxes(-1, -2), local[..., 3:]) * sign[..., None]
    moment = np.cross(point - center, force)
    return force, direct, moment


def native_sign_fixture():
    """A real CPU MuJoCo frictional single contact, with both geometry orders."""
    import mujoco

    support = ('<body name="support"><freejoint/>'
               '<geom name="support_geom" type="sphere" size=".05" mass="100"/></body>')
    body = ('<body name="object" pos="0 .006 .097"><freejoint name="object_joint"/>'
            '<geom name="object_geom" type="sphere" size=".05" mass=".2"/></body>')
    trials = []
    for children in ((support, body), (body, support)):
        xml = ('<mujoco><option timestep=".002" integrator="implicitfast"/>'
               '<default><geom condim="6" friction="1 .02 .01"/></default><worldbody>'
               + "".join(children) + '</worldbody></mujoco>')
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        dof = int(model.jnt_dofadr[model.joint("object_joint").id])
        data.qvel[dof:dof + 6] = (.4, -.15, -.02, 1.3, -.7, 8.0)
        mujoco.mj_forward(model, data)
        velocity_before = data.qvel[dof:dof + 6].copy()
        mujoco.mj_step(model, data)
        velocity_after = data.qvel[dof:dof + 6]
        require(data.ncon == 1 and data.contact[0].efc_address >= 0, "Fixture lost its one constrained contact")
        contact = data.contact[0]
        geometry_id = model.geom("object_geom").id
        second = bool(contact.geom[1] == geometry_id)
        require(second != bool(contact.geom[0] == geometry_id), "Fixture does not expose a unique object contact")
        local = np.empty(6)
        mujoco.mj_contactForce(model, data, 0, local)
        frame = contact.frame.reshape(3, 3)
        center = data.xipos[model.body("object").id].copy()
        force, direct, moment = wrench_on_object(frame, local, contact.pos, center, second)
        observed = .2 * (velocity_after[:3] - velocity_before[:3])
        gravity = .2 * model.opt.gravity
        signed_error = np.linalg.norm(observed - DT * (force + gravity))
        flipped_error = np.linalg.norm(observed - DT * (-force + gravity))
        angular_impulse = float(model.body_inertia[model.body("object").id, 0]) * (velocity_after[3:] - velocity_before[3:])
        angular_error = np.linalg.norm(angular_impulse - DT * (moment + direct))
        require(signed_error < 1e-10 and angular_error < 1e-10 and flipped_error > 1e-4,
                "Native solver impulse disagrees with the independently signed world wrench")
        require(np.linalg.norm(direct) > 1e-6, "Native fixture did not exert a direct contact couple")
        trials.append(dict(geometry_pair=contact.geom.tolist(), object_is_second=second, point_world_m=contact.pos.tolist(),
                           force_on_object_world_n=force.tolist(), direct_torque_world_nm=direct.tolist(),
                           correct_linear_impulse_error_ns=float(signed_error), flipped_linear_impulse_error_ns=float(flipped_error),
                           angular_impulse_error_nms=float(angular_error)))
    require({row["object_is_second"] for row in trials} == {False, True}, "Fixture did not exercise both object slots")
    return dict(backend="Native CPU MuJoCo", compiled_mujoco_version=mujoco.__version__, trials=trials)


def contact_audit(debug_path, data, geometry_ids, *, geometry_source, trusted_native=False):
    """Validate independent local-to-world transformations on sparse exported contact rows."""
    from collections import Counter

    packets = load_cpu(debug_path, numpy_allowed=trusted_native)
    witnesses = Counter()
    max_errors = {}
    lookup = {key: index for index, key in enumerate(zip(data["episode_id"].tolist(), data["step_id"].tolist()))}
    all_tagged = all(isinstance(block, dict) and "contacts_by_substep" in block for block in packets)

    def metric(name, value):
        max_errors[name] = max(max_errors.get(name, 0.), float(np.abs(value).max(initial=0.)))

    def packets_and_links():
        for block in packets:
            if isinstance(block, dict) and "contacts_by_substep" in block:
                lane, = block["lanes"]
                row = lookup.get((block["episode_id"], block["step_id"]))
                require(row is not None, "Debug packet control is absent from raw Oracle records")
                substeps = block["contacts_by_substep"]
                require(len(substeps) == TICKS, "Debug packet does not cover all 10 real solves")
                for step, packet in enumerate(substeps):
                    yield packet, (row, step, lane)
            else:
                yield block.get("sample", block) if isinstance(block, dict) else block, None

    for packet, link in packets_and_links():
        is_warp = isinstance(packet, dict) and "contacts" in packet
        if is_warp:
            contact = {key: np.asarray(value) for key, value in packet["contacts"].items()}
            signed = contact["object_is_second_geometry"]
            center = np.asarray(packet["world"]["object_com_world_m"])[contact["world"]]
            eligible = contact["solver_row_valid"]
        elif isinstance(packet, (list, tuple)):
            if not packet:
                if link is not None and data["valid"][link[:2]]:
                    row, step = link[:2]
                    metric("linked_net_hand_force_n", data["hand"][row, step, :, :3])
                    metric("linked_net_hand_torque_nm", data["hand"][row, step, :, 3:])
                    metric("linked_other_force_n", data["other"][row, step, :3])
                    metric("linked_other_torque_nm", data["other"][row, step, 3:])
                    witnesses["linked_valid_substeps"] += 1
                continue
            contact = {key: np.asarray([row[key] for row in packet]) for key in packet[0]}
            signed = contact.get("object_is_second_geometry")
            center = contact["object_com_world_m"]
            eligible = np.ones(len(center), dtype=bool)
        else:
            raise ValueError("Unrecognized contact debug archive")
        pair = contact["geometry_pair"]
        if geometry_ids is not None:
            matches = np.isin(pair, geometry_ids)
            require(np.all(matches.sum(axis=-1) == 1), "Debug row does not name exactly one compiled object geometry")
            derived = matches[:, 1]
            require(signed is None or np.array_equal(signed, derived), "Stored contact geometry side reversed")
            signed = derived
        if signed is None:
            witnesses["native_rows_missing_geometry_identity"] += len(pair)
            continue
        witnesses["valid_contact_rows"] += int(eligible.sum())
        witnesses["object_first"] += int((eligible & ~signed).sum())
        witnesses["object_second"] += int((eligible & signed).sum())
        witnesses["left_hand_rows"] += int((eligible & (contact["hand_side"] == 0)).sum())
        witnesses["right_hand_rows"] += int((eligible & (contact["hand_side"] == 1)).sum())
        frame = contact["frame_world_rows"][eligible].astype(np.float64)
        local = contact["geom_index_1_local_wrench_force_then_torque"][eligible]
        point = contact["point_world_m"][eligible]
        force, direct, moment = wrench_on_object(frame, local, point, center[eligible], signed[eligible])
        metric("frame_orthogonality", frame @ frame.swapaxes(-1, -2) - np.eye(3))
        witnesses["nonzero_force_rows"] += int((np.linalg.norm(force, axis=-1) > 1e-7).sum())
        witnesses["direct_couple_rows"] += int((np.linalg.norm(direct, axis=-1) > 1e-7).sum())
        metric("signed_world_force_n", force - contact["force_on_object_world_n"][eligible])
        metric("total_world_com_torque_nm", moment + direct - contact["total_torque_at_object_com_world_nm"][eligible])
        if "direct_torque_world_nm" in contact:
            metric("direct_world_torque_nm", direct - contact["direct_torque_world_nm"][eligible])
        else:
            components = contact["direct_torsional_torque_world_nm"] + contact["direct_rolling_torque_world_nm"]
            metric("direct_world_torque_nm", direct - components[eligible])
        if "tangential_relative_speed_mps" in contact:
            speed = np.linalg.norm(multiply(frame, contact["relative_velocity_geom1_minus_geom0_world_mps"][eligible])[..., 1:], axis=-1)
            exported = contact["tangential_relative_speed_mps"][eligible]
            finite = np.isfinite(speed) & np.isfinite(exported)
            metric("tangential_speed_mps", speed[finite] - exported[finite])
        if link is not None:
            row, step, lane = link
            require(np.all(contact["world"] == lane), "Debug packet includes an unregistered source lane")
            if not data["valid"][row, step]:
                witnesses["linked_invalid_substeps"] += 1
                continue
            witnesses["linked_valid_substeps"] += 1
            if is_warp:
                stage_com = np.asarray(packet["world"]["object_com_world_m"])[lane]
                stage_clock = np.asarray(packet["world"]["solver_clock_s"])[lane]
                clock_error = float(abs(stage_clock - data["time_before_s"][row, step] - data["dt_s"][row, step]))
                clock_slack = 3e-6 + 2 * np.finfo(np.asarray(stage_clock).dtype).eps * abs(stage_clock)
                require(clock_error <= clock_slack, "Warp's after-solve raw contact clock is off by more than one 2 ms step")
                metric("linked_after_clock_s", clock_error)
            else:
                stage_com = center
            metric("linked_solver_center_m", stage_com - data["before"][row, step, :3])
            side = contact["hand_side"][eligible]
            region = contact["hand_region"][eligible]
            for index in range(2):
                own = side == index
                expected = data["hand"][row, step, index]
                metric("linked_net_hand_force_n", force[own].sum(axis=0) - expected[:3])
                metric("linked_net_hand_torque_nm", (moment[own] + direct[own]).sum(axis=0) - expected[3:])
                if "hand_direct_torque_world_nm" in data:
                    metric("linked_hand_direct_torque_nm", direct[own].sum(axis=0) - data["hand_direct_torque_world_nm"][row, step, index])
                if "region_wrench_world" in data:
                    for region_index in range(6):
                        part = own & (region == region_index)
                        expected = data["region_wrench_world"][row, step, index, region_index]
                        metric("linked_region_force_n", force[part].sum(axis=0) - expected[:3])
                        metric("linked_region_torque_nm", (moment[part] + direct[part]).sum(axis=0) - expected[3:])
                        if "region_normal_load_n" in data:
                            within = (contact["distance_m"][eligible] <= .0005) & (local[:, 0] > 0)
                            load = local[part & within, 0].sum(dtype=np.float64)
                            metric("linked_region_normal_load_n", load - data["region_normal_load_n"][row, step, index, region_index])
            if not is_warp:
                other = side < 0
                expected = data["other"][row, step]
                metric("linked_other_force_n", force[other].sum(axis=0) - expected[:3])
                metric("linked_other_torque_nm", (moment[other] + direct[other]).sum(axis=0) - expected[3:])
    tolerances = dict(signed_world_force_n=2e-4, total_world_com_torque_nm=1e-5, direct_world_torque_nm=1e-5,
                      frame_orthogonality=1e-5, tangential_speed_mps=1e-4, linked_solver_center_m=5e-6,
                      linked_net_hand_force_n=2e-4, linked_net_hand_torque_nm=2e-5,
                      linked_region_force_n=2e-4, linked_region_torque_nm=2e-5,
                      linked_region_normal_load_n=2e-4,
                      linked_hand_direct_torque_nm=2e-5, linked_other_force_n=2e-4, linked_other_torque_nm=2e-5)
    for name, error in max_errors.items():
        if name in tolerances:
            require(error <= tolerances[name], f"Raw debug contact {name} differs by {error}")
    return dict(packets=len(packets), totals=dict(witnesses), maximum_absolute_errors=max_errors,
                geometry_identity_source=geometry_source,
                all_packets_labeled_with_control_ids=all_tagged,
                linked_non_hand_contacts_audited="linked_other_force_n" in max_errors)


def audit(args):
    data = records(args.records)
    report = json.loads(args.report.read_text(encoding="utf8"))
    asset = report["asset"]
    mass, inertia, geometry_ids = compiled_cube(asset, args.model)
    geometry_source = "independently loaded task model" if args.model is not None else "stored contact sign only"
    if "object_geom_ids" in report:
        reported_ids = np.asarray(report["object_geom_ids"])
        require(geometry_ids is None or np.array_equal(np.sort(geometry_ids), np.sort(reported_ids)), "Reported object geometry differs from the compiled model")
        if geometry_ids is None:
            geometry_ids = reported_ids
            geometry_source = "Oracle report's compiled geometry list"
    if args.manifest is not None:
        manifest = json.loads(args.manifest.read_text(encoding="utf8"))
        identity = manifest.get("scene_identity", {})
        if "compiled_physics" in identity:
            require(identity["compiled_physics"] == asset, "Manifest's compiled physics differs from Oracle")
        if geometry_ids is None and "object_geom_ids" in identity:
            geometry_ids = np.asarray(identity["object_geom_ids"])
            geometry_source = "campaign manifest's compiled geometry list"
    if args.object_geom_id:
        explicit = np.asarray(args.object_geom_id)
        require(geometry_ids is None or np.array_equal(np.sort(geometry_ids), np.sort(explicit)), "Geometry ID bindings conflict")
        if geometry_ids is None:
            geometry_source = "explicit geometry ID"
        geometry_ids = explicit
    gravity = np.asarray(asset["gravity"])
    require(np.allclose(data["gravity"], gravity, atol=2e-6, rtol=0), "Physical trace gravity differs from compiled specification")
    limits = {str(h): dict(position_mm=p, rotation_deg=r) for h, (p, r) in LIMITS.items()}
    require(report["gate_limits"] == limits, "Published gate thresholds differ from registration")
    valid, successors, _ = link_controls(data)
    require(valid.any(), "No continuous physical controls")
    modes = mode_masks(data, successors)
    counts = {name: int((mask & valid).sum()) for name, mask in modes.items()}
    mode_episodes = {name: len(np.unique(data["episode_id"][mask & valid])) for name, mask in modes.items()}
    missing = [name for name, count in counts.items() if not count]
    resolutions, empty_horizons = add_horizons(data, valid, successors, modes, mass, inertia, asset["gravcomp"])
    k_choice = args.selected_k
    if k_choice is None and report["split"] == "independent":
        k_choice = 5
    candidates = (5, 10, 2, 1) if k_choice is None else (k_choice,)
    passing = [k for k in candidates if resolutions[str(k)]["numeric_gate"]]
    full = resolutions["10"]["numeric_gate"]
    numeric = bool(passing) and full
    status = "BLOCKED" if empty_horizons else "FAIL" if not numeric else "BLOCKED" if missing else "PASS"
    impulse, impulse_by_mode = closure(data, valid, mass, inertia, asset["gravcomp"], modes)
    valid_controls = int(valid.sum())
    measured = dict(status=status, split=report["split"], numeric_gate=numeric, chosen_k=passing[0] if numeric else None,
                    total_controls=len(valid), valid_controls=valid_controls, raw_substeps=valid_controls * TICKS,
                    mode_control_counts=counts, mode_distinct_episode_counts=mode_episodes,
                    missing_modes=missing, missing_horizons=empty_horizons,
                    full_resolution_gate=full, substep_momentum_closure=impulse,
                    substep_momentum_closure_by_control_mode=impulse_by_mode, resolutions=resolutions)
    compare_report(report, measured)
    measured["source_sha256"] = {name: sha256(path) for name, path in
                                 (("records", args.records), ("report", args.report), ("compiled_model_input", args.model),
                                  ("contacts", args.contacts), ("manifest", args.manifest),
                                  ("split_manifest", args.split_manifest)) if path is not None}
    measured["verification"] = dict(arithmetic_and_gate_recomputed=True, independent_compiled_asset=args.model is not None,
                                    future_measured_loads_used_for_oracle_only=True,
                                    valid_clocks_500hz=True, valid_links=int((successors >= 0).sum()),
                                    logged_solver_center_checked="object_com_world_m" in data)
    if args.split_manifest is not None:
        split = json.loads(args.split_manifest.read_text(encoding="utf8"))
        role = {"development": "development", "independent": "qualification"}.get(report["split"])
        require(role is not None, "Diagnostic controls have no registered split")
        require(report["split_manifest_sha256"] == measured["source_sha256"]["split_manifest"], "Oracle split manifest digest mismatch")
        ranges = split["splits"][role]["reference_ranges"]
        require(report["seed_reference_ranges"] == ranges, "Oracle seed ranges differ from the frozen split")
        all_cursor = data["reference_cursor"]
        require(all_cursor.shape == valid.shape and all_cursor.dtype.kind in "iu" and np.all(all_cursor >= -1),
                "Oracle reference cursor has an invalid shape, type or sentinel")
        fixture = all_cursor == -1
        reference = ~fixture
        require(reference.any(), "No reference-linked controls in a registered Oracle")
        require(np.all(valid[fixture]), "A free-flight fixture has invalid or discontinuous 500 Hz physical solves")
        require(not np.any(data["hand"][fixture]) and not np.any(data["other"][fixture]),
                "A non-reference free-flight fixture contains a contact wrench")
        fixture_episodes = np.unique(data["episode_id"][fixture])
        reference_episodes = np.unique(data["episode_id"][reference])
        require(not np.intersect1d(fixture_episodes, reference_episodes).size,
                "Free-flight fixture shares a physical episode with reference-linked controls")
        cursor = all_cursor[reference]
        assigned = {
            name: np.logical_or.reduce([(cursor >= lower) & (cursor < upper) for lower, upper in entry["reference_ranges"]])
            for name, entry in split["splits"].items()
        }
        require(assigned[role].all() and not any(mask.any() for name, mask in assigned.items() if name != role),
                "Physical Oracle control cursor lies outside its exclusive frozen reference role")
        measured["verification"]["source_reference_split"] = dict(role=role, ranges=ranges, checked_controls=len(cursor),
                                                                    unique_visited_reference_frames=len(np.unique(cursor)),
                                                                    reference_episode_count=len(reference_episodes),
                                                                    isolated_no_contact_fixture_controls=int(fixture.sum()),
                                                                    isolated_no_contact_fixture_episode_count=len(fixture_episodes))
    if "object_com_world_m" in data:
        center = data["object_com_world_m"][valid]
        actual_centers = data["before"][valid, ..., :3]
        error = np.linalg.norm(center - actual_centers, axis=-1)
        require(np.all(error < 5e-6), "Solver COM is inconsistent with the measured pre-solve pose")
        measured["verification"]["solver_com_to_pre_pose_m"] = stats(error)
        measured["verification"]["solver_com_to_post_pose_m"] = stats(np.linalg.norm(center - data["after"][valid, ..., :3], axis=-1))
    if "elapsed_s" in data:
        require(np.all(np.abs(data["elapsed_s"][valid] - DT) <= 1e-5), "Reported physical elapsed time is incompatible with a 2 ms solve")
        measured["verification"]["actual_elapsed_time_error_s"] = stats(np.abs(data["elapsed_s"][valid] - DT))
    if {"physical_valid", "solver_failure", "overflow"} <= data.keys():
        consistent = data["physical_valid"] & ~data["solver_failure"] & ~data["overflow"]
        require(not np.any(data["valid"] & ~consistent), "A failed/overflowed physical solve was admitted")
        measured["verification"]["raw_fault_counts"] = {name: int(data[name].sum()) for name in ("solver_failure", "overflow")}
    if {"contact_mode", "region_normal_load_n"} <= data.keys():
        active = (data["region_normal_load_n"] > .05).any(axis=-1)
        mode = active[..., 0].astype(np.uint8) + 2 * active[..., 1].astype(np.uint8)
        require(np.array_equal(mode, data["contact_mode"]), "Logged loaded hand mode differs from regional loads")
        measured["verification"]["loaded_hand_mode_valid_substep_counts"] = dict(
            zip(("none", "left", "right", "both"), np.bincount(mode[valid].ravel(), minlength=4).tolist(), strict=True))
    if args.contacts is not None:
        measured["sparse_contact_frame_audit"] = contact_audit(args.contacts, data, geometry_ids, geometry_source=geometry_source,
                                                             trusted_native=args.trusted_native_contacts)
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, help="substep_oracle.pt or its lossless .npz export")
    parser.add_argument("--report", type=Path, help="oracle.json from the same campaign")
    parser.add_argument("--model", type=Path, help="verify the original task XML or compiled MJB inertial specification")
    parser.add_argument("--contacts", type=Path, help="optional selected_raw_contacts.pt")
    parser.add_argument("--manifest", type=Path, help="optional campaign manifest to bind by hash")
    parser.add_argument("--split-manifest", type=Path, help="verify all physical cursors against the frozen split registration")
    parser.add_argument("--object-geom-id", type=int, action="append", help="explicit object geometry ID from a verified compiled model")
    parser.add_argument("--trusted-native-contacts", action="store_true", help="allow legacy pickled NumPy Native packets from this trusted run")
    parser.add_argument("--native-sign-fixture", action="store_true", help="exercise both object geometry slots in the real CPU solver")
    parser.add_argument("--selected-k", type=int, choices=BINS, help="explicit registered Independent resolution when supplied")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if (args.records is None) != (args.report is None) or (args.records is None and not args.native_sign_fixture):
        parser.error("provide --records and --report together, or run --native-sign-fixture")
    result = audit(args) if args.records is not None else {}
    if args.native_sign_fixture:
        result["independent_native_solver_fixture"] = native_sign_fixture()
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        print(output, end="")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf8")


if __name__ == "__main__":
    main()
