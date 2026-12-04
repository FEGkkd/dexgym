"""Qualify Cube1 dynamics on held-out physics and matched Warp perturbations."""

from dataclasses import replace
import math
from pathlib import Path

import torch
from torch.nn.functional import cosine_similarity

from ..mdp import (
    ACTION_DIM, CONTROL_DT, _cap, _rate_limit, _unit, commit_history, conjugate,
    exp_so3, orientation_error, quaternion_product, rotate, trajectory_twist,
)
from .codec import DELTA_DIM, DELTA_SLICES, STATE_SLICES, rotation_delta
from .task_adapter import task_memory, unpack_history, unpack_progress


HORIZONS = (1, 4, 8)
PREDICTION_LIMITS = {
    1: dict(object_position_mm=2., object_rotation_deg=2., keypoint_mm=2.),
    4: dict(object_position_mm=5., object_rotation_deg=5., keypoint_mm=4.),
    8: dict(object_position_mm=10., object_rotation_deg=10., keypoint_mm=8.),
}
SIGN_AGREEMENT = .80
COSINE_MEDIAN = .70
MIN_RESPONSES = 24
OBJECT_RESPONSE_FLOORS = {"object_position": .00005, "object_rotation": math.radians(.05)}
AXIS_GROUPS = (
    ("left_finger", 0, 20), ("right_finger", 20, 40),
    ("left_wrist_translation", 40, 43), ("right_wrist_translation", 43, 46),
    ("left_wrist_rotation", 46, 49), ("right_wrist_rotation", 49, 52),
)
MOMENTUM_FIELDS = (
    ("finger_q", "finger_qd"),
    ("wrist_position", "wrist_linear_velocity"), ("wrist_rotation", "wrist_angular_velocity"),
    ("object_position", "object_linear_velocity"), ("object_rotation", "object_angular_velocity"),
)


def _percentile(values, quantile):
    if not values.numel():
        return None
    return float(torch.quantile(values.to(torch.float32), quantile))


def constant_velocity(codec, start, duration):
    """Advance measured positions and world rotations without changing velocities."""
    delta = start.new_zeros((*start.shape[:-1], DELTA_DIM))
    for position, velocity in MOMENTUM_FIELDS:
        delta[..., DELTA_SLICES[position]] = duration * start[..., STATE_SLICES[velocity]]
    return codec.integrate(start, delta)


def _prediction_errors(codec, predicted, measured, measured_geometry):
    d = codec.difference(measured, predicted)
    geom = codec.decode(predicted)
    errors = {
        "finger_position_rad": d[:, DELTA_SLICES["finger_q"]].abs().amax(-1),
        "finger_velocity_rad_s": d[:, DELTA_SLICES["finger_qd"]].abs().amax(-1),
        "keypoint_mm": (geom.hand_points - measured_geometry.hand_points).norm(dim=-1).flatten(1).amax(-1) * 1000,
    }
    for key in ("wrist", "object"):
        for field, suffix, factor in (
            ("position", "mm", 1000.), ("rotation", "deg", 180 / math.pi),
            ("linear_velocity", "m_s", 1.), ("angular_velocity", "rad_s", 1.),
        ):
            vector = d[:, DELTA_SLICES[f"{key}_{field}"]].reshape(len(d), -1, 3)
            errors[f"{key}_{field}_{suffix}"] = vector.norm(dim=-1).amax(-1) * factor
    obj_local_p = geom.object_pose[:, None, :3] - geom.wrist_pose[..., :3]
    true_local_p = measured_geometry.object_pose[:, None, :3] - measured_geometry.wrist_pose[..., :3]
    gp = conjugate(geom.wrist_pose[..., 3:])
    tp = conjugate(measured_geometry.wrist_pose[..., 3:])
    errors["relative_object_position_mm"] = (rotate(gp, obj_local_p) - rotate(tp, true_local_p)).norm(dim=-1).amax(-1) * 1000
    gr = quaternion_product(gp, geom.object_pose[:, None, 3:])
    tr = quaternion_product(tp, measured_geometry.object_pose[:, None, 3:])
    errors["relative_object_rotation_deg"] = orientation_error(gr, tr).norm(dim=-1).amax(-1) * (180 / math.pi)
    return errors


def _prediction_groups(w, stop, valid):
    contact = w["contact"][:, :stop].reshape(len(valid), stop, 2, 6).bool().any(dim=-1)
    count = contact[:, -1].sum(-1)
    switch = (contact[:, 1:] != contact[:, :-1]).flatten(1).any(-1)
    # Use two consecutive measured control intervals when one is available.
    if stop == 1 and w["contact"].shape[1] > 1:
        next_contact = w["contact"][:, 1].reshape(len(valid), 2, 6).bool().any(dim=-1)
        next_valid = w["valid"][:, 1] & w["full_step"][:, 1]
        switch = (next_contact != contact[:, 0]).any(-1) & next_valid
    start = w["x"][:, 0]
    moving = ((start[:, STATE_SLICES["object_linear_velocity"]].norm(dim=-1) >= .03)
              | (start[:, STATE_SLICES["object_angular_velocity"]].norm(dim=-1) >= .4))
    difficult = (w["penetration_m"][:, :stop].amax(dim=(1, 2)) >= .002)
    difficult |= w["task_failure"][:, :stop].any(-1) | w["command_infeasible"][:, :stop].any(-1)
    masks = dict(all=torch.ones_like(valid), static=~moving, dynamic=moving, no_contact=count == 0,
                 single_hand=count == 1, double_hand=count == 2, contact_switch=switch, difficult=difficult)
    return {name: flag & valid for name, flag in masks.items()}


def _error_report(errors, mask):
    result = {}
    for name, vector in errors.items():
        selected = vector[mask]
        finite = selected[torch.isfinite(selected)]
        result[name] = dict(count=int(finite.numel()), nonfinite=int(selected.numel() - finite.numel()),
                            p95=_percentile(finite, .95),
                            rms=float(finite.square().mean().sqrt()) if finite.numel() else None)
    return result


@torch.no_grad()
def prediction_report(engine, *, split="qualification", batch=1024, seed=7301, evidence_path=None):
    """Same measured starting state, issued controls, and valid labels for all predictors."""
    task = engine.task
    generator = torch.Generator(device=engine.device).manual_seed(seed)
    window = engine.buffer.sample(batch, max(HORIZONS), generator=generator, split=split)
    sim = task.simulator_context[window["env"]]
    current = initial = window["x"][:, 0]
    auxiliary = window["aux"][:, 0]
    valid = (window["valid"] & window["full_step"] & window["mask"].bool()).long().cumprod(1).bool()
    horizons, trace = {}, {}
    for index in range(max(HORIZONS)):
        command = window["u"][:, index]
        current, _ = engine.wm(current, command, task.dynamics(current, sim, auxiliary))
        auxiliary = task.replay_auxiliary(auxiliary, window["c"][:, index])
        step = index + 1
        if step not in HORIZONS:
            continue
        measured = window["x1"][:, index]
        geometry = task.codec.decode(measured)
        cv = constant_velocity(task.codec, initial, step * CONTROL_DT)
        alternatives = {"world_model": current, "persistence": initial, "constant_velocity": cv}
        groups = _prediction_groups(window, step, valid[:, index])
        results = {}
        for key, pred in alternatives.items():
            errors = _prediction_errors(task.codec, pred, measured, geometry)
            results[key] = {name: _error_report(errors, mask) for name, mask in groups.items()}
        thresholds = PREDICTION_LIMITS[step]
        all_wm = results["world_model"]["all"]
        passed = all(all_wm[k]["p95"] is not None and all_wm[k]["p95"] <= value
                     and all_wm[k]["nonfinite"] == 0 for k, value in thresholds.items())
        horizons[str(step)] = {"pass": passed, "thresholds": thresholds,
                               "denominators": {name: int(mask.sum()) for name, mask in groups.items()},
                               "predictors": results}
        if evidence_path is not None:
            trace[str(step)] = {name: value.cpu() for name, value in (alternatives | {"measured": measured}).items()}
            trace[str(step)]["groups"] = {k: v.cpu() for k, v in groups.items()}
    if evidence_path is not None:
        torch.save({"input": initial.cpu(), "commands": window["u"].cpu(), "start_lane": window["env"].cpu(),
                    "episode_id": window["episode_id"][:, 0].cpu(),
                    "reference_cursor": window["reference_cursor"][:, 0].cpu(),
                    "steps": trace}, Path(evidence_path))
    anchors = torch.stack((window["episode_id"][:, 0], window["reference_cursor"][:, 0]), -1)
    return {"split": split, "seed": seed, "requested_windows": batch, "same_reference_new_physics": True,
            "distinct_episode_cursor_pairs": len(anchors.unique(dim=0)),
            "distinct_episode_ids": len(anchors[:, 0].unique()),
            "static_limits": {"linear_speed_m_s": .03, "angular_speed_rad_s": .4},
            "difficult_penetration_m": .002, "horizons": horizons}


def _directions(device):
    eye = torch.eye(ACTION_DIM, device=device)
    descriptions = [{"name": f"axis_{i:02d}", "group": group, "axis": i}
                    for group, first, last in AXIS_GROUPS for i in range(first, last)]
    combinations = (
        ("left_multi_finger", [0, 4, 8, 12, 16], [1, -1, 1, -1, 1]),
        ("right_multi_finger", [20, 24, 28, 32, 36], [1, -1, 1, -1, 1]),
        ("left_wrist_se3", [40, 42, 47], [1, -1, 1]),
        ("right_wrist_se3", [43, 45, 50], [1, -1, 1]),
        ("opposing_wrist_translation", [40, 43], [1, -1]),
        ("opposing_wrist_rotation", [46, 49], [1, -1]),
        ("coupled_fingers", [1, 5, 21, 25], [1, -1, 1, -1]),
        ("finger_wrist_cross_hand", [4, 24, 40, 49], [1, -1, 1, 1]),
    )
    mixed = []
    for name, indices, signs in combinations:
        mixed.append((eye[indices] * eye.new_tensor(signs)[:, None]).sum(0) / math.sqrt(len(indices)))
        descriptions.append({"name": name, "group": "multi_axis", "axis": None})
    return torch.cat((eye, torch.stack(mixed))), descriptions


def _world_rotation_tangent(matrix, derivative):
    """For the matrix curve R(a), the skew part of dR R^T is world-frame omega."""
    change = derivative @ matrix.transpose(-2, -1)
    skew = 0.5 * (change - change.transpose(-2, -1))
    return torch.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), dim=-1)


def _model_action_response(engine, state, memory, sim, base, direction, start_auxiliary):
    task = engine.task
    zeros = base.new_zeros(len(base))

    def dynamics(amplitude):
        x, m, aux = state, memory, start_auxiliary
        output = []
        for tick in range(max(HORIZONS)):
            action = base + amplitude[:, None] * direction if tick == 0 else base
            decoded = task.decode(action, m)
            issued = task.commands.encode(decoded.issued)
            x, _ = engine.wm(x, issued, task.dynamics(x, sim, aux))
            # Only valid non-terminal physical pairs are scored. Progress is
            # deterministic here and control history is the actual R0 decoder.
            progress = unpack_progress(m)
            progress = replace(progress, cursor=progress.cursor + 1, steps=progress.steps + 1)
            m = task_memory(progress, commit_history(unpack_history(m), decoded))
            aux = task.replay_auxiliary(aux, issued)
            if tick + 1 in HORIZONS:
                output.append(x)
        return torch.stack(output)

    # Only the first directional derivative is needed. Reverse-over-reverse
    # JVP can introduce undefined second derivatives at zero-angle chart points.
    predicted, sensitivity = torch.func.jvp(dynamics, (zeros,), (torch.ones_like(zeros),))
    sl = STATE_SLICES["object_rotation"]
    rotation = _world_rotation_tangent(predicted[..., sl].unflatten(-1, (3, 3)),
                                       sensitivity[..., sl].unflatten(-1, (3, 3)))
    return {"object_position": sensitivity[..., STATE_SLICES["object_position"]],
            "object_rotation": rotation, "finger_q": sensitivity[..., STATE_SLICES["finger_q"]]}


def _clock(physical):
    if physical.device.type == "cuda":
        import warp as wp

        with physical.batch.stream():
            return wp.to_torch(physical.batch.data.time).reshape(-1).clone()
    return torch.tensor([v.time for v in physical.batch.physics.data], dtype=torch.float64)


def _measured_step(physical, action):
    """Read the clock inside the solved interval before autoreset can replace it."""
    solve = physical.batch.step
    elapsed = None

    def observe(issued):
        nonlocal elapsed
        before = _clock(physical)
        contact = solve(issued)
        elapsed = _clock(physical) - before
        return contact

    physical.batch.step = observe
    try:
        return physical.step(action), elapsed
    finally:
        physical.batch.step = solve


def _wrist_signature(step, previous, scales):
    prior_pose = previous.previous_command.wrist_pose
    prior_twist = previous.previous_wrist_twist
    reference = step.goal.wrist_pose
    requested = step.action.requested.wrist_pose
    actual = step.action.issued.wrist_pose
    twist = trajectory_twist(prior_pose, requested)
    linear = _rate_limit(twist[..., :3], prior_twist[..., :3], scales.linear_speed, scales.linear_acceleration)
    angular = _rate_limit(twist[..., 3:], prior_twist[..., 3:], scales.angular_speed, scales.angular_acceleration)
    base_position, base_rotation = prior_pose[..., :3], prior_pose[..., 3:]
    ref_position, ref_rotation = reference[..., :3], reference[..., 3:]
    position = base_position + CONTROL_DT * linear
    projected_position = ref_position + _cap(position - ref_position, scales.translation_m)
    rotation = _unit(quaternion_product(exp_so3(CONTROL_DT * angular), base_rotation))
    projected_rotation = _unit(quaternion_product(
        exp_so3(_cap(orientation_error(ref_rotation, rotation), scales.rotation_rad)), ref_rotation,
    ))
    position_candidates = torch.stack((position, projected_position, ref_position, base_position), dim=-2)
    rotation_candidates = torch.stack((rotation, projected_rotation, ref_rotation, base_rotation), dim=-2)
    position_matches = (actual[..., None, :3] - position_candidates).norm(dim=-1) <= 1e-6
    rotation_matches = orientation_error(actual[..., None, 3:], rotation_candidates).norm(dim=-1) <= 1e-5
    return torch.cat((position_matches.flatten(1), rotation_matches.flatten(1),
                      linear.norm(dim=-1) >= scales.linear_speed - 1e-5,
                      angular.norm(dim=-1) >= scales.angular_speed - 1e-5,
                      (linear - _cap(prior_twist[..., :3], scales.linear_speed)).norm(dim=-1)
                      >= scales.linear_acceleration * CONTROL_DT - 1e-5,
                      (angular - _cap(prior_twist[..., 3:], scales.angular_speed)).norm(dim=-1)
                      >= scales.angular_acceleration * CONTROL_DT - 1e-5), dim=-1)


def _branch_signature(step, raw, lower, upper, previous, scales):
    """Raw, joint, wrist projection and slew signatures of the hard controller."""
    bounded = raw.clamp(-1., 1.)
    groups = bounded[:, 40:].reshape(-1, 4, 3).norm(dim=-1) >= 1.
    finger = step.action.requested.finger_q
    return torch.cat((raw.abs() >= 1., groups, finger <= lower, finger >= upper,
                      _wrist_signature(step, previous, scales)), dim=-1)


def _full_interval(elapsed):
    return torch.isfinite(elapsed) & ((elapsed - CONTROL_DT).abs() <= 2e-5)


def _physical_flags(step, full):
    return torch.stack((full, step.transition.done, step.contacts.overflow,
                        step.action.command_infeasible, step.transition.numerical_failure), dim=-1)


def _solved_substeps(physical, elapsed):
    counts = (elapsed / physical.model.opt.timestep).nan_to_num(nan=0., posinf=0., neginf=0.)
    return counts.round().long().clamp_min(0).sum()


def _solver_warmstart(physical):
    if physical.device.type == "cuda":
        import warp as wp

        with physical.batch.stream():
            return wp.to_torch(physical.batch.data.qacc_warmstart).clone()
    return torch.stack([torch.as_tensor(data.qacc_warmstart.copy()) for data in physical.batch.physics.data])


def _warm_probe(engine, physical, obs, centers, steps, *, save_raw):
    """Drive identical control proposals before probing the measured contact state."""
    task = engine.task
    count = len(centers)
    prefix_valid = torch.ones(count, dtype=torch.bool, device=physical.device)
    substeps = torch.zeros((), dtype=torch.long, device=physical.device)
    complete = torch.zeros_like(substeps)
    trace = []
    for _ in range(steps):
        # Evaluate the frozen deterministic policy on the center of each
        # quartet. Every solver sees exactly the same proposed command.
        proposal = engine.actor(obs[centers])
        raw = obs.new_zeros((physical.num_envs, ACTION_DIM))
        raw[:count * 4] = proposal.repeat_interleave(4, 0)
        previous = physical.history
        solved, elapsed = _measured_step(physical, raw)
        full = _full_interval(elapsed)
        flags = _physical_flags(solved, full)[:count * 4].reshape(count, 4, 5)
        prefix_valid &= (flags[..., 0] & ~flags[..., 1:].any(-1)).all(-1)
        complete += full.sum()
        substeps += _solved_substeps(physical, elapsed)
        contact = (solved.contacts.fraction[:count * 4] > 0).reshape(count, 4, 2, 6)
        obs = solved.observation
        if save_raw:
            signature = _branch_signature(solved, raw, physical.lower, physical.upper,
                                          previous, physical.config.action)
            trace.append(dict(
                center_action=proposal.cpu(), physical_flags=flags.cpu(), contact_region_active=contact.cpu(),
                controller_signature=signature[:count * 4].reshape(count, 4, -1).cpu(),
                issued_command=task.commands.encode(solved.action.issued)[:count * 4].reshape(count, 4, -1).cpu(),
                elapsed_seconds=elapsed[:count * 4].reshape(count, 4).cpu(),
            ))
    state = task.codec.encode(physical._state)[:count * 4].reshape(count, 4, -1)
    memory = task.encode_memory(task_memory(physical.progress, physical.history))
    memory = memory[:count * 4].reshape(count, 4, -1)
    warmstart = _solver_warmstart(physical)[:count * 4].reshape(count, 4, -1)
    # Match the full encoded state and controller history exactly. A warm
    # branch that reset or diverged is reported but never scored as a pair.
    state_match = (state == state[:, :1]).all(dim=(1, 2))
    memory_match = (memory == memory[:, :1]).all(dim=(1, 2))
    solver_match = (warmstart == warmstart[:, :1]).all(dim=(1, 2))
    pulse_contact = contact[:, 0].any(-1)
    report = dict(before_pulse_valid=prefix_valid, pulse_state_match=state_match,
                  pulse_controller_match=memory_match, pulse_solver_match=solver_match,
                  pulse_contact_hands=pulse_contact,
                  pulse_reference_cursor=physical.progress.cursor[centers],
                  pulse_state_max_component_diff=(state - state[:, :1]).abs().amax(dim=(1, 2)))
    if save_raw:
        report["raw"] = {key: torch.stack([tick[key] for tick in trace]) for key in trace[0]}
        report["state_at_pulse"] = state.cpu()
        report["controller_at_pulse"] = memory.cpu()
        report["solver_warmstart_at_pulse"] = warmstart.cpu()
    return obs, report, substeps, complete


@torch.no_grad()
def _physical_pairs(engine, physical, frames, directions, epsilon, *, save_raw=False, prefix_steps=0):
    task = engine.task
    device, count = physical.device, len(frames)
    lanes = physical.num_envs
    if lanes < count * 4:
        raise ValueError("Physical batch lacks four matched worlds per perturbation")
    seeds = frames.repeat_interleave(4)
    seeds = torch.cat((seeds, seeds[:1].expand(lanes - len(seeds))))
    obs = physical.reset(frames=seeds)
    initial = task.codec.encode(physical._state)
    i = torch.arange(count, device=device) * 4
    if not torch.equal(initial[:count * 4], initial[i].repeat_interleave(4, 0)):
        raise RuntimeError("Matched Warp reset lanes do not share identical physical state")
    prefix = None
    if prefix_steps:
        obs, prefix, warm_substeps, warm_complete = _warm_probe(
            engine, physical, obs, i, prefix_steps, save_raw=save_raw,
        )
        initial = task.codec.encode(physical._state)
        prefix["physical_solver_substeps"] = warm_substeps
        prefix["completed_physical_intervals"] = warm_complete
    p = task_memory(physical.progress, physical.history)
    memory = {k: v[i].clone() for k, v in p.items()}
    aux = task.auxiliary(memory)
    # Probe within the proposal bounds. With a saturated teacher center many
    # raw axes would lose all excitation before entering the real control law.
    base = engine.actor(obs[i]).clamp(-.70, .70)
    tail = base[:, 40:].unflatten(-1, (4, 3))
    tail = tail * (.80 / tail.norm(dim=-1, keepdim=True).clamp_min(.80))
    base = torch.cat((base[:, :40], tail.flatten(1)), dim=-1)
    raw = base.new_zeros((lanes, ACTION_DIM))
    raw[:count * 4] = base.repeat_interleave(4, 0)
    cases = raw.clone()
    # Lane order: independent center solves, positive probe, negative probe.
    cases[i + 2] += epsilon * directions
    cases[i + 3] -= epsilon * directions

    commands = []
    states = []
    masks = {name: torch.ones(count, device=device, dtype=torch.bool)
             for name in ("valid", "controller_modes", "contact_modes", "excited")}
    if prefix is not None:
        masks["valid"] &= (prefix["before_pulse_valid"] & prefix["pulse_state_match"]
                           & prefix["pulse_controller_match"] & prefix["pulse_solver_match"])
    outcomes, raw_flags = {}, []
    substeps = torch.zeros((), device=device, dtype=torch.long)
    complete = torch.zeros_like(substeps)
    for tick in range(max(HORIZONS)):
        action = cases if tick == 0 else raw
        previous = physical.history
        physics, elapsed = _measured_step(physical, action)
        substeps += _solved_substeps(physical, elapsed)
        full = _full_interval(elapsed)
        complete += full.sum()
        physics_flags = _physical_flags(physics, full)
        physics_flags = physics_flags[:count * 4].reshape(count, 4, 5)
        step_valid = physics_flags[..., 0] & ~physics_flags[..., 1:].any(-1)
        masks["valid"] &= step_valid.all(-1)
        groups = (physics.contacts.fraction[:count * 4] > 0).reshape(count, 4, -1)
        masks["contact_modes"] &= (groups == groups[:, :1]).all(dim=(1, 2))
        signatures = _branch_signature(physics, action, physical.lower, physical.upper,
                                       previous, physical.config.action)
        signatures = signatures[:count * 4].reshape(count, 4, -1)
        same_branch = (signatures == signatures[:, :1]).all(dim=(1, 2))
        command = task.commands.encode(physics.action.issued)[:count * 4].reshape(count, 4, -1)
        commands.append(command)
        plus, minus = command[:, 2] - command[:, 0], command[:, 3] - command[:, 0]
        norm = (plus - minus).norm(dim=-1)
        masks["controller_modes"] &= same_branch & ((plus + minus).norm(dim=-1) <= .25 * norm + 1e-5)
        if save_raw:
            raw_flags.append(dict(physical_flags=physics_flags.cpu(), contact_region_active=groups.cpu(),
                                  controller_signature=signatures.cpu(),
                                  elapsed_seconds=elapsed[:count * 4].reshape(count, 4).cpu()))
        if tick == 0:
            masks["excited"] &= norm > 1e-6
        if tick + 1 in HORIZONS:
            outcomes[tick + 1] = {k: v.clone() for k, v in masks.items()}
            states.append(task.codec.encode(physics.state)[:count * 4].reshape(count, 4, -1))
    return (initial[i], memory, aux, base, torch.stack(states), outcomes,
            torch.stack(commands), substeps, complete, raw_flags, prefix)


def _physical_derivative(codec, measured, epsilon):
    truth = codec.difference(measured[:, :, 3], measured[:, :, 2]) / (2. * epsilon)
    noise = codec.difference(measured[:, :, 0], measured[:, :, 1])
    return truth, noise


def _response_significant(difference, noise, floor):
    """Test half the central displacement against repeat noise and the physical floor."""
    return difference.norm(dim=-1) >= (5 * noise.norm(dim=-1)).clamp_min(floor)


def _response_metrics(gradient, truth, noise, eligible, floor, epsilon):
    strong = eligible & _response_significant(epsilon * truth, noise, floor)
    finite = torch.isfinite(gradient).all(-1)
    measured = strong & finite
    g, t = gradient[measured], truth[measured]
    if len(t):
        component = t.abs().argmax(-1, keepdim=True)
        agree = g.gather(-1, component).sign() == t.gather(-1, component).sign()
        cosine = cosine_similarity(g, t)
        relative = (g - t).norm(dim=-1) / t.norm(dim=-1).clamp_min(1e-12)
        dot_positive = float((cosine > 0).float().mean())
        sign = float(agree.float().mean())
    else:
        cosine = relative = truth.new_empty(0)
        sign = dot_positive = None
    physical_noise = noise[eligible].norm(dim=-1)
    return {"eligible": int(eligible.sum()), "strong_response": int(strong.sum()),
            "nonfinite_model_response": int((strong & ~finite).sum()), "compared": int(measured.sum()),
            "direction_agreement": sign, "positive_dot_fraction": dot_positive,
            "cosine_median": _percentile(cosine, .5), "relative_magnitude_error_median": _percentile(relative, .5),
            "repeat_noise_p95": _percentile(physical_noise, .95)}


def _gradient_ok(row):
    return (row["compared"] >= MIN_RESPONSES and row["nonfinite_model_response"] == 0
            and row["direction_agreement"] >= SIGN_AGREEMENT and row["cosine_median"] >= COSINE_MEDIAN)


def _case_summary(masks, active):
    return {"planned": int(active.sum()),
            "valid_complete_nonterminal": int((active & masks["valid"]).sum()),
            "controller_switch_or_curvature": int((active & masks["valid"] & ~masks["controller_modes"]).sum()),
            "contact_region_change": int((active & masks["valid"] & ~masks["contact_modes"]).sum()),
            "no_executed_action_excitation": int((active & masks["valid"] & ~masks["excited"]).sum())}


def legal_probe_frames(physical_env, *, prefix_steps=0):
    """Reset-qualified anchors that fit the complete probe before a known boundary."""
    if prefix_steps not in (0, 4, 5, 6, 7, 8):
        raise ValueError("Choose bare RSI or four to eight diagnostic policy controls")
    window = prefix_steps + max(HORIZONS)
    if window >= physical_env.config.horizon:
        raise ValueError(f"A {window}-step probe reaches the physical time limit")
    starts = physical_env.starts
    return starts[starts + window < physical_env.num_states - 1]


@torch.inference_mode(False)
def gradient_report(engine, physical_env, *, frames=None, epsilon=.05, seed=7302, evidence_path=None,
                    prefix_steps=0):
    """Measure physical action gradients, optionally after an ungated diagnostic contact prefix."""
    if physical_env is engine.task.physical:
        raise ValueError("Qualification requires a fresh simulator, separate from learning")
    if not 0 < epsilon <= .1 or physical_env.num_envs < 4 or physical_env.device != engine.device:
        raise ValueError("Need four matched solver lanes and an in-bound central probe")
    if physical_env.reference.sha256 != engine.task.physical.reference.sha256:
        raise ValueError("Physical and model qualification reference differs")
    device = physical_env.device
    directions, rows = _directions(device)
    eligible = legal_probe_frames(physical_env, prefix_steps=prefix_steps)
    if frames is None:
        # Draw disjoint new physical episodes from the same clip.
        indices = torch.randperm(len(eligible), device=device,
                               generator=torch.Generator(device=device).manual_seed(seed))
        frames = eligible[indices[:min(len(eligible), 12)]].sort().values
    else:
        frames = torch.as_tensor(frames, dtype=torch.long, device=device)
    if frames.ndim != 1 or not len(frames) or frames.unique().numel() != len(frames):
        raise ValueError("Provide distinct valid RSI frames")
    legal = torch.isin(frames, eligible)
    if not bool(legal.all()):
        raise ValueError(f"Probe frames are outside reset-qualified continuous physical windows: {frames[~legal].tolist()}")
    indices = torch.arange(len(directions), device=device).repeat_interleave(len(frames))
    cases = frames.repeat(len(directions))
    chunk_size = physical_env.num_envs // 4
    masks = {h: {} for h in HORIZONS}
    predictions, outcomes, repeated, command_trace, state_trace, base_trace = [], [], [], [], [], []
    flag_trace, prefixes, prefix_flag_trace = {}, {}, {}
    physical_steps = torch.zeros((), device=device, dtype=torch.long)
    full_intervals = torch.zeros_like(physical_steps)
    for chosen, case_frames in zip(indices.split(chunk_size), cases.split(chunk_size), strict=True):
        controls = directions[chosen]
        paired = _physical_pairs(
            engine, physical_env, case_frames, controls, epsilon,
            save_raw=evidence_path is not None, prefix_steps=prefix_steps,
        )
        state, memory, aux, base, measured, valid, commands, substeps, full, raw_flags, prefix = paired
        if prefix is not None:
            for name, value in prefix.items():
                if name == "raw":
                    for key, flag in value.items():
                        prefix_flag_trace.setdefault(key, []).append(flag)
                else:
                    prefixes.setdefault(name, []).append(value)
        physical_steps += substeps
        full_intervals += full
        sim = engine.task.simulator_context[:1].expand(len(chosen), -1)
        with torch.enable_grad():
            predicted = _model_action_response(engine, state, memory, sim, base, controls, aux)
        physical, noise = _physical_derivative(engine.task.codec, measured, epsilon)
        predictions.append(torch.cat(tuple(predicted.values()), -1))
        outcomes.append(physical)
        repeated.append(noise)
        if evidence_path is not None:
            command_trace.append(commands.cpu())
            state_trace.append(measured.cpu())
            base_trace.append(base.cpu())
            for name in raw_flags[0]:
                flag_trace.setdefault(name, []).append(torch.stack([tick[name] for tick in raw_flags]))
        for h in HORIZONS:
            for name, mask in valid[h].items():
                masks[h].setdefault(name, []).append(mask)
    model = torch.cat(predictions, 1).detach()
    physical = torch.cat(outcomes, 1)
    repeat = torch.cat(repeated, 1)
    diagnostic, prefix_trace = None, {}
    if prefix_steps:
        full_prefix = sum(int(v) for v in prefixes.pop("completed_physical_intervals"))
        prefix_substeps = sum(int(v) for v in prefixes.pop("physical_solver_substeps"))
        prefix_trace = {name: torch.cat(parts, 0) for name, parts in prefixes.items()}
        before = prefix_trace["before_pulse_valid"]
        state_ok, memory_ok = prefix_trace["pulse_state_match"], prefix_trace["pulse_controller_match"]
        solver_ok = prefix_trace["pulse_solver_match"]
        matched = before & state_ok & memory_ok & solver_ok
        hands = prefix_trace["pulse_contact_hands"]
        diagnostic = dict(prefix_steps=prefix_steps, qualification_gate_eligible=False,
                          intent="supplemental_diagnosis_after_identical_frozen_policy_commands",
                          before_pulse_valid=int(before.sum()),
                          matched_pulse_starts=int(matched.sum()),
                          warmup_invalid=int((~before).sum()),
                          pulse_state_mismatch=int((before & ~state_ok).sum()),
                          pulse_controller_mismatch=int((before & ~memory_ok).sum()),
                          pulse_solver_warmstart_mismatch=int((before & ~solver_ok).sum()),
                          contact_hands={name: int((matched & (hands == hands.new_tensor(mask)).all(-1)).sum())
                                         for name, mask in (("none", (False, False)), ("left", (True, False)),
                                                            ("right", (False, True)), ("both", (True, True)))},
                          physical_transitions=full_prefix, physical_solver_substeps=prefix_substeps)
    reports, trace = {}, {}
    response_fields = {"object_position": (slice(0, 3), OBJECT_RESPONSE_FLOORS["object_position"]),
                       "object_rotation": (slice(3, 6), OBJECT_RESPONSE_FLOORS["object_rotation"])}
    for j, h in enumerate(HORIZONS):
        flags = {name: torch.cat(parts) for name, parts in masks[h].items()}
        eligible = torch.stack(tuple(flags.values())).all(0)

        def summarize(selection):
            legal = eligible & selection
            state = _case_summary(flags, selection)
            for name, (prediction_slice, floor) in response_fields.items():
                actual_slice = DELTA_SLICES[name]
                state[name] = _response_metrics(model[j, :, prediction_slice], physical[j, :, actual_slice],
                                                repeat[j, :, actual_slice], legal, floor, epsilon)
            return state

        overall = summarize(torch.ones_like(eligible))
        per_direction = []
        for idx, desc in enumerate(rows):
            per_direction.append(desc | summarize(indices == idx))
        left_single = (indices < 20) | ((indices >= 40) & (indices < 43)) | ((indices >= 46) & (indices < 49))
        single = indices < ACTION_DIM
        opposite_half = torch.where(left_single[:, None], physical[j, :, 20:40], physical[j, :, :20])
        opposite_model = torch.where(left_single[:, None], model[j, :, 26:46], model[j, :, 6:26])
        opposite_noise = torch.where(left_single[:, None], repeat[j, :, 20:40], repeat[j, :, :20])
        opposite = _response_metrics(opposite_model, opposite_half, opposite_noise, eligible & single, 1e-4, epsilon)
        meets = all(_gradient_ok(overall[n]) for n in response_fields)
        reports[str(h)] = {"pass": meets and not prefix_steps, "overall": overall,
                           "axes": per_direction, "opposite_hand_finger_response": opposite,
                           "mixed_axes": summarize(indices >= ACTION_DIM)}
        if diagnostic is not None:
            hands = prefix_trace["pulse_contact_hands"]
            reports[str(h)]["diagnostic_thresholds_met"] = meets
            reports[str(h)]["pulse_contact_groups"] = {
                name: summarize((hands == hands.new_tensor(mask)).all(-1))
                for name, mask in (("none", (False, False)), ("left", (True, False)),
                                   ("right", (False, True)), ("both", (True, True)))
            }
        trace[str(h)] = flags
    if evidence_path is not None:
        evidence = {"probe_direction_id": indices.cpu(), "directions": directions.cpu(), "start_frame": cases.cpu(),
                    "model_derivative": model.cpu(), "physical_derivative": physical.cpu(),
                    "physical_repeat_noise": repeat.cpu(), "issued_command": torch.cat(command_trace, 1),
                    "states_center_repeat_plus_minus": torch.cat(state_trace, 1),
                    "center_action": torch.cat(base_trace, 0),
                    "lane_order": ("center", "repeat", "plus", "minus"),
                    "physical_flag_order": ("full", "terminal", "overflow", "command_infeasible", "numerical_failure"),
                    "raw_per_tick": {key: torch.cat(parts, 1) for key, parts in flag_trace.items()},
                    "eligibility": {h: {k: v.cpu() for k, v in m.items()} for h, m in trace.items()}}
        if diagnostic is not None:
            evidence["prefix_steps"] = prefix_steps
            evidence["physical_batch_id"] = (torch.arange(len(cases)) // chunk_size)
            evidence["prefix_at_pulse"] = {key: value.cpu() for key, value in prefix_trace.items()}
            evidence["prefix_raw_per_tick"] = {key: torch.cat(parts, 1) for key, parts in prefix_flag_trace.items()}
        torch.save(evidence, Path(evidence_path))
    report = {"seed": seed, "probe": "central_first_action_with_fixed_later_raw_actions",
            "background_action": "PPO/actor mean clipped to an interior diagnostic range",
            "epsilon_raw_action": epsilon, "center_repeats": 2, "start_frames": frames.tolist(),
            "single_axes": ACTION_DIM, "multi_axis_directions": len(rows) - ACTION_DIM,
            "attempted_physical_transitions": math.ceil(len(cases) / chunk_size) * physical_env.num_envs * max(HORIZONS),
            "physical_transitions": int(full_intervals), "physical_solver_substeps": int(physical_steps),
            "thresholds": {"direction_agreement": SIGN_AGREEMENT, "cosine_median": COSINE_MEDIAN,
                           "minimum_responses": MIN_RESPONSES}, "horizons": reports}
    if diagnostic is not None:
        report["dynamic_contact_diagnostic"] = diagnostic
        report["attempted_physical_transitions"] += (
            math.ceil(len(cases) / chunk_size) * physical_env.num_envs * prefix_steps
        )
        report["physical_transitions"] += diagnostic["physical_transitions"]
        report["physical_solver_substeps"] += diagnostic["physical_solver_substeps"]
    return report


def qualification_report(prediction, gradients):
    """Choose the longest measured prediction horizon with validated action derivatives."""
    if gradients.get("dynamic_contact_diagnostic") is not None:
        raise ValueError("Supplemental contact probes cannot replace the preregistered gradient gate")
    passing = [h for h in HORIZONS
               if prediction["horizons"][str(h)]["pass"] and gradients["horizons"][str(h)]["pass"]]
    return {"status": "PASS" if passing else "FAIL", "qualified_horizon": max(passing, default=None),
            "passing_horizons": passing, "prediction": prediction, "gradient": gradients}
