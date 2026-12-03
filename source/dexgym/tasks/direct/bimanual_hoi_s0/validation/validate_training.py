"""Run D4 on the frozen Reference and the genuine Native and CUDA environments."""

import argparse
from contextlib import contextmanager
from dataclasses import fields
import gc
from importlib.metadata import PackageNotFoundError, version
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import warp as wp

from ..env import EnvConfig, REFERENCE_PATH, TrackingEnv
from ..mdp import Command, next_goal_index, observation, reward
from ..ppo_train import PPOConfig, make_models, start_ids, timeout_corrected_rewards, to_observation
from ..physics.contract import HAND_REGIONS
from ..physics.wrist_control import CONTROL_DT, PHYSICS_DT, SUBSTEPS
from ..sim_batch import world_pose


SCALING_WORLDS = (1, 8, 64, 128, 256, 512, 1024, 2048)
PARITY_LIMITS = {
    "finger_q_rad": .01, "finger_qd_rad_s": 1., "wrist_position_m": .0001,
    "wrist_orientation_rad": np.deg2rad(.1), "wrist_twist_max_component": .10,
    "object_position_m": .002, "object_orientation_rad": np.deg2rad(2.),
    "object_linear_velocity_m_s": .08, "object_angular_velocity_rad_s": 1.,
    "hand_points_m": .003, "signed_surface_distance_m": .003,
    "object_penetration_m": .002, "self_penetration_m": .002, "cross_penetration_m": .002,
    "contact_fraction": .40,
    "reward.total": .08, "reward.object_tracking": .12, "reward.hand_tracking": .08,
    "reward.contact_acquisition": .08, "reward.contact_maintenance": .20, "reward.regularization": .06,
    "reward.regularizers.action_rate": 2e-6, "reward.regularizers.action_acceleration": 2e-6,
    "reward.regularizers.wrist_residual": 2e-6, "reward.regularizers.collision": .025,
    "reward.regularizers.force": .06, "reward.regularizers.finger_boundary": .002,
    "oracle_reward": 3e-6, "control_clock_seconds": 2e-6,
}
RESET_STORAGE_ATOL = 2e-6
MIN_STABILITY_WORLDS = 64
MIN_STABILITY_CYCLES = 1000


def _np(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _massaged(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value)}")


def _write(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False, default=_massaged) + "\n", encoding="utf-8")


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _maximum(value):
    return float(np.max(value, initial=0))


def _max_delta(a, b):
    a, b = _np(a), _np(b)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    return _maximum(np.abs(a.astype(float) - b.astype(float)))


def _xyz(a, b):
    return np.linalg.norm(a[..., :3] - b[..., :3], axis=-1)


def _angle(a, b):
    shape = a.shape[:-1]
    inv = Rotation.from_quat(a.reshape(-1, 4)).inv()
    return (inv * Rotation.from_quat(b.reshape(-1, 4))).magnitude().reshape(shape)


def _relative(wrist, obj):
    count = wrist.shape[0]
    basis = Rotation.from_quat(wrist[..., 3:].reshape(-1, 4)).inv()
    xyz = (obj[:, None, :3] - wrist[..., :3]).reshape(-1, 3)
    quat = np.repeat(obj[:, 3:], 2, axis=0)
    return np.c_[basis.apply(xyz), (basis * Rotation.from_quat(quat)).as_quat()].reshape(count, 2, 7)


def _local_landmarks(wrists, points):
    size = points.shape
    local_rotation = Rotation.from_quat(wrists[..., 3:].reshape(-1, 4)).inv().as_matrix().reshape(*size[:2], 3, 3)
    return np.einsum("nsij,nspj->nspi", local_rotation, points - wrists[:, :, None, :3])


def _contact_score_scalar(values, goal, config):
    mask, valid = _np(goal.contact_mask), _np(goal.contact_valid)
    output = []
    for row, expected, known in zip(values, mask, valid, strict=True):
        by_hand = []
        for per_hand, selected, certainty in zip(row, expected, known, strict=True):
            scores = [config.neutral_contact + (1. if high else config.uncertain_contact_weight)
                      * (float(score) - config.neutral_contact)
                      for score, active, high in zip(per_hand, selected, certainty, strict=True) if active]
            if scores:
                by_hand.append(sum(scores) / len(scores))
        output.append(sum(by_hand) / len(by_hand) if by_hand else config.neutral_contact)
    return np.asarray(output)


def independent_reward(step, previous, config):
    """Compute each reward component via NumPy and SciPy SO(3), without MDP reward code."""
    state, goal, contact, action = step.state, step.goal, step.contacts, step.action
    world, target = _np(state.object_pose), _np(goal.object_pose)
    velocity_error = _np(state.object_twist) - _np(goal.object_twist)
    obj = np.exp(
        -_xyz(world, target) / config.position_m
        - _angle(world[:, 3:], target[:, 3:]) / config.rotation_rad
        - np.linalg.norm(velocity_error[:, :3], axis=-1) / config.linear_velocity_m_s
        - np.linalg.norm(velocity_error[:, 3:], axis=-1) / config.angular_velocity_rad_s
    )
    wrist, wrist_target = _np(state.wrist_pose), _np(goal.wrist_pose)
    rel, rel_target = _relative(wrist, world), _relative(wrist_target, target)
    hand_delta = _local_landmarks(wrist, _np(state.hand_points)) - _local_landmarks(wrist_target, _np(goal.hand_points))
    finger = np.abs(_np(state.finger_q) - _np(goal.finger_q)).reshape(len(world), 2, 20).mean(-1)
    hands = np.mean(
        .25 * np.exp(-finger / config.finger_rad)
        + .40 * np.exp(-np.linalg.norm(hand_delta, axis=-1).mean(-1) / config.keypoint_m)
        + .20 * np.exp(-_xyz(wrist, wrist_target) / config.wrist_position_m
                       - _angle(wrist[..., 3:], wrist_target[..., 3:]) / config.wrist_rotation_rad)
        + .15 * np.exp(-_xyz(rel, rel_target) / config.relative_position_m
                       - _angle(rel[..., 3:], rel_target[..., 3:]) / config.relative_rotation_rad), axis=-1,
    )
    acquire = _contact_score_scalar(np.exp(-np.abs(_np(state.surface_distance)) / config.acquisition_m), goal, config)
    maintain = _contact_score_scalar(np.clip(_np(contact.fraction), 0, 1), goal, config)
    a, old, older = map(_np, (action.bounded_action, previous.previous_action, previous.previous_previous_action))
    depths = [_np(getattr(contact, name + "_penetration")) for name in ("object", "self", "cross")]
    max_depth = np.max(depths, axis=0)
    force = _np(contact.peak_normal_force).max(axis=(-2, -1))
    regularizers = {
        "action_rate": config.action_rate_weight * ((a - old)**2).mean(-1),
        "action_acceleration": config.action_acceleration_weight * ((a - 2 * old + older)**2).mean(-1),
        "wrist_residual": config.wrist_residual_weight * (a[:, 40:]**2).mean(-1),
        "collision": config.collision_weight * np.clip(
            (max_depth - config.collision_slack_m) / config.collision_scale_m, 0, 2,
        )**2,
        "force": config.force_weight * np.clip((force - config.force_slack_n) / config.force_scale_n, 0, 2)**2,
        "finger_boundary": config.boundary_weight * np.abs(
            _np(action.requested.finger_q) - _np(action.issued.finger_q),
        ).mean(-1),
    }
    penalty = sum(regularizers.values())
    total = .45 * obj + .25 * hands + .15 * acquire + .15 * maintain - penalty
    valid = ~(_np(contact.solver_failure) | _np(contact.overflow))
    return {key: np.where(valid, value, 0.) for key, value in dict(
        total=total, object_tracking=obj, hand_tracking=hands, contact_acquisition=acquire,
        contact_maintenance=maintain, regularization=penalty,
        **{"regularizers." + key: value for key, value in regularizers.items()},
    ).items()}


def _reward_fields(value):
    return dict(**{field.name: getattr(value, field.name) for field in fields(value) if field.name != "regularizers"},
                **{"regularizers." + name: item for name, item in value.regularizers.items()})


def _device_times(env):
    if env.device.type == "cpu":
        return np.asarray([data.time for data in env.batch.physics.data])
    import warp as wp

    with env.batch.stream():
        return _np(wp.to_torch(env.batch.data.time).clone()).reshape(-1)


def _make_env(args, worlds, starts, device=None, horizon=None):
    return TrackingEnv(EnvConfig(num_envs=worlds, device=device or args.device, horizon=horizon or args.horizon,
                                 seed=args.seed, contacts_per_world=args.contacts,
                                 constraints_per_world=args.constraints),
                       reference_path=args.reference, qualified_frames=starts)


def _compare_pair(cpu, gpu):
    c, g = cpu.state, gpu.state
    object_cpu, object_gpu = _np(c.object_pose), _np(g.object_pose)
    wrist_cpu, wrist_gpu = _np(c.wrist_pose), _np(g.wrist_pose)
    # Duty is an integer count over ten substeps. Compare the counts before
    # division so an exact 4/10 difference obeys its existing inclusive gate.
    contact_steps = _max_delta(np.rint(_np(cpu.contacts.fraction) * SUBSTEPS),
                               np.rint(_np(gpu.contacts.fraction) * SUBSTEPS))
    out = {
        "finger_q_rad": _max_delta(c.finger_q, g.finger_q),
        "finger_qd_rad_s": _max_delta(c.finger_qd, g.finger_qd),
        "wrist_position_m": _maximum(_xyz(wrist_cpu, wrist_gpu)),
        "wrist_orientation_rad": _maximum(_angle(wrist_cpu[..., 3:], wrist_gpu[..., 3:])),
        "wrist_twist_max_component": _max_delta(c.wrist_twist, g.wrist_twist),
        "object_position_m": _maximum(_xyz(object_cpu, object_gpu)),
        "object_orientation_rad": _maximum(_angle(object_cpu[:, 3:], object_gpu[:, 3:])),
        "object_linear_velocity_m_s": _maximum(_xyz(_np(c.object_twist), _np(g.object_twist))),
        "object_angular_velocity_rad_s": _maximum(np.linalg.norm(_np(c.object_twist)[..., 3:]
                                                               - _np(g.object_twist)[..., 3:], axis=-1)),
        "hand_points_m": _maximum(_xyz(_np(c.hand_points), _np(g.hand_points))),
        "signed_surface_distance_m": _max_delta(c.surface_distance, g.surface_distance),
        "contact_fraction": None if contact_steps is None else contact_steps / SUBSTEPS,
    }
    for name in ("object_penetration", "self_penetration", "cross_penetration"):
        out[name + "_m"] = _max_delta(getattr(cpu.contacts, name), getattr(gpu.contacts, name))
    for name, full in _reward_fields(cpu.reward).items():
        out["reward." + name] = _max_delta(full, _reward_fields(gpu.reward)[name])
    return out


def _native_contact_samples(batch):
    layout = batch.layout
    geom_ids = {layout.model.geom(i).name or f"geom_{i}": i for i in range(layout.model.ngeom)}
    return [
        [(world, tuple(geom_ids[name] for name in hit.geom), hit.distance, hit.normal_force)
         for world, contacts in enumerate(substep) for hit in contacts]
        for substep in batch.physics.read_contacts().substeps
    ]


@contextmanager
def _capture_warp_contact_samples(batch):
    """Read the backend's actual solved rows only in correctness validation."""
    original = batch._contacts
    samples = []

    def capture():
        result = original()
        count = int(_np(batch._nacon).reshape(-1)[0])
        if not 0 <= count <= len(batch._contact_index):
            raise RuntimeError(f"Packed GPU contacts exceed validator capacity at {count} rows")
        arrays = (batch._world, batch._pairs, batch._dist, batch._normal_force)
        samples.append(list(zip(*(_np(value[:count]).copy() for value in arrays), strict=True)))
        return result

    batch._contacts = capture
    try:
        yield samples
    finally:
        batch._contacts = original


def _scalar_contact_summary(samples, layout, worlds):
    if len(samples) != SUBSTEPS:
        raise ValueError(f"Expected {SUBSTEPS} contact observations, got {len(samples)}")
    peaks = np.zeros((SUBSTEPS, worlds, 2, 6))
    loads = np.zeros_like(peaks)
    depths = np.zeros((worlds, 3))
    strongest = {}
    for tick, rows in enumerate(samples):
        for world, (a, b), distance, force in rows:
            world, a, b = int(world), int(a), int(b)
            if not (0 <= world < worlds and 0 <= a < len(layout.hand_side) and 0 <= b < len(layout.hand_side)):
                continue
            if not np.isfinite(distance) or force is None or not np.isfinite(force):
                raise ValueError("A valid solved contact has a missing or non-finite distance or force")
            hand = b if a in layout.object_geom_ids else a if b in layout.object_geom_ids else None
            sa, sb = layout.hand_side[a], layout.hand_side[b]
            if hand is not None and layout.hand_side[hand] >= 0:
                category = 0
                side, region = int(layout.hand_side[hand]), int(layout.hand_region[hand])
                if region >= 0 and distance <= .0005:
                    index = (tick, world, side, region)
                    loads[index] += max(0., force)
                    if force > peaks[index]:
                        peaks[index] = force
                        strongest[index] = (layout.model.geom(a).name, layout.model.geom(b).name)
            elif sa >= 0 and sb >= 0:
                category = 1 if sa == sb else 2
            else:
                continue
            depths[world, category] = max(depths[world, category], -distance)
    return loads, peaks, depths, strongest


def _contact_diagnostics(native_rows, warp_rows, cpu, gpu, a, b, starts):
    witnesses = (_scalar_contact_summary(native_rows, cpu.batch.layout, cpu.num_envs),
                 _scalar_contact_summary(warp_rows, gpu.batch.layout, gpu.num_envs))
    names = ("object_penetration", "self_penetration", "cross_penetration")
    within = {}
    thresholds = (.05, float(np.float32(.05)))
    loaded = [(loads > threshold) for (loads, _, _, _), threshold in zip(witnesses, thresholds, strict=True)]
    peak_only = [(peaks > threshold).mean(axis=0)
                 for (_, peaks, _, _), threshold in zip(witnesses, thresholds, strict=True)]
    for backend, (_, forces, depth, _), active, observed in zip(
        ("native", "warp"), witnesses, loaded, (a.contacts, b.contacts), strict=True,
    ):
        within[backend] = dict(
            fraction_abs=_max_delta(active.mean(axis=0), observed.fraction),
            normal_force_n_abs=_max_delta(forces.max(axis=0), observed.peak_normal_force),
            penetration_m_abs=_max_delta(depth, np.column_stack([_np(getattr(observed, name)) for name in names])),
        )
    left, right = [entry[1] for entry in witnesses]
    difference = loaded[0].sum(axis=0) - loaded[1].sum(axis=0)
    mismatch = np.argwhere(difference)
    ranked = sorted(mismatch, key=lambda index: -abs(difference[tuple(index)]))
    intent = _np(a.goal.contact_mask)
    region_examples = []
    for world, side, region in ranked[:12]:
        index = (world, side, region)
        region_examples.append(dict(
            frame=int(starts[world]), world=int(world), side=("left", "right")[side], region=HAND_REGIONS[region],
            intent=bool(intent[index]),
            native_peak_force_by_substep_n=left[(slice(None), *index)].tolist(),
            warp_peak_force_by_substep_n=right[(slice(None), *index)].tolist(),
            native_total_normal_load_by_substep_n=witnesses[0][0][(slice(None), *index)].tolist(),
            warp_total_normal_load_by_substep_n=witnesses[1][0][(slice(None), *index)].tolist(),
            native_strongest_pair_by_substep=[witnesses[0][3].get((tick, *index)) for tick in range(SUBSTEPS)],
            warp_strongest_pair_by_substep=[witnesses[1][3].get((tick, *index)) for tick in range(SUBSTEPS)],
        ))
    passed = all(all(value is not None and value <= 3e-6 for value in metrics.values()) for metrics in within.values())
    return dict(status="PASS" if passed else "FAIL", scalar_oracle=within,
                prior_peak_only_control_max_fraction_delta=_max_delta(*peak_only),
                different_regional_substep_counts=len(mismatch), max_regions_reported=12, regional_force_examples=region_examples)


@torch.inference_mode()
def correctness(args, native_starts, warp_starts):
    common = np.intersect1d(native_starts, warp_starts)
    if len(common) < 2:
        return dict(status="BLOCKED", reason="At least two independently qualified common starts required")
    n = min(8, len(common))
    cpu = _make_env(args, n, common, "cpu")
    gpu = _make_env(args, n, common)
    selected = common[np.linspace(0, len(common) - 1, n, dtype=int)]
    rng = np.random.default_rng(args.seed)
    measured = []
    for trial in range(4):
        action = torch.from_numpy((rng.normal(0., .06, size=(n, 52)) if trial else np.zeros((n, 52))).astype(np.float32))
        initial_c, initial_g = cpu.reset(selected), gpu.reset(selected)
        began_c, began_g = _device_times(cpu), _device_times(gpu)
        history_c, history_g = cpu.history, gpu.history
        a = cpu.step(action, auto_reset=False)
        with _capture_warp_contact_samples(gpu.batch) as raw_warp:
            b = gpu.step(action.to(gpu.device), auto_reset=False)
        raw_native = _native_contact_samples(cpu.batch)
        contact_check = _contact_diagnostics(raw_native, raw_warp, cpu, gpu, a, b, selected)
        final_c, final_g = _device_times(cpu), _device_times(gpu)
        error = _compare_pair(a, b)
        error["control_clock_seconds"] = max(_maximum(np.abs(final_c - began_c - CONTROL_DT)),
                                             _maximum(np.abs(final_g - began_g - CONTROL_DT)))
        oracles = {}
        for tag, row, prev, cfg in (("native", a, history_c, cpu.config.reward), ("warp", b, history_g, gpu.config.reward)):
            oracles[tag] = {key: _max_delta(value, _reward_fields(row.reward)[key])
                            for key, value in independent_reward(row, prev, cfg).items()}
        error["oracle_reward"] = max(v for rows in oracles.values() for v in rows.values())
        violations = [k for k, value in error.items() if value is None or not value <= PARITY_LIMITS[k]]
        same_termination = all(np.array_equal(_np(getattr(a.transition, name)), _np(getattr(b.transition, name)))
                               for name in ("failure", "reference_end", "truncated"))
        no_faults = not bool((a.contacts.overflow | a.contacts.solver_failure).any()) and not bool(
            (b.contacts.overflow | b.contacts.solver_failure).any(),
        )
        measured.append(dict(trial=trial, starts=selected.tolist(), signed_action_std=.06 if trial else 0.,
                             maxima=error, independent_reward_component_absolute_error=oracles,
                             contact_scalar_aggregation=contact_check,
                             observation_start_abs=_max_delta(initial_c, initial_g),
                             observation_end_abs=_max_delta(a.observation, b.observation),
                             violations=violations, flags_match=same_termination, no_solver_faults=no_faults,
                             status="PASS" if not violations and same_termination and no_faults
                             and contact_check["status"] == "PASS" else "FAIL"))
    return dict(status="PASS" if all(row["status"] == "PASS" for row in measured) else "FAIL",
                native_float_bits=64, warp_float_bits=32, reference_sha256=cpu.reference.sha256,
                intervals_per_input=1, substeps_per_interval=SUBSTEPS, thresholds=PARITY_LIMITS,
                native_physics_dt_s=cpu.model.opt.timestep, warp_source_model_physics_dt_s=gpu.model.opt.timestep,
                rows=measured)


def _arrays_in(value, prefix=""):
    if torch.is_tensor(value):
        return {prefix: value.detach().clone()}
    result = {}
    for field in fields(value):
        name = f"{prefix}.{field.name}" if prefix else field.name
        result.update(_arrays_in(getattr(value, field.name), name))
    return result


def _physics_snapshot(batch):
    with batch.stream():
        raw = {name: getattr(batch, name).detach().clone()
               for name in ("qpos", "qvel", "ctrl", "_previous_wrist")}
        for name in ("time", "act", "qacc_warmstart", "qfrc_applied", "xfrc_applied", "eq_active", "mocap_pos", "mocap_quat"):
            value = getattr(batch.data, name, None)
            if value is not None and value.size:
                raw[name] = wp.to_torch(value).detach().clone()
        return raw


def _snapshot(env, obs):
    with env.batch.stream():
        raw = _physics_snapshot(env.batch)
        return {**raw, **_arrays_in(env.progress, "progress"), **_arrays_in(env.history, "history"),
                **_arrays_in(env._state, "state"), "obs": obs.detach().clone()}


def _masked_maxima(before, after, mask):
    return {name: _max_delta(before[name][mask], after[name][mask]) for name in before}


def _joint_output_equal(actual, expected, mask):
    for name, tol in (("fraction", 1e-6), ("peak_normal_force", .12),
                      ("object_penetration", 3e-6), ("self_penetration", 3e-6), ("cross_penetration", 3e-6)):
        value = _max_delta(getattr(actual.contacts, name)[mask], getattr(expected.contacts, name)[mask])
        if value is None or value > tol:
            return False
    for name, value in _arrays_in(actual.state).items():
        expected_state = getattr(expected.state, name)
        tolerance = 2e-5 if value.dtype.is_floating_point else 0.
        diff = _max_delta(value[mask], expected_state[mask])
        if diff is None or diff > tolerance:
            return False
    return True


def _actions(count, index, device):
    cols = torch.arange(count * 52, dtype=torch.float32, device=device).reshape(count, 52)
    return .04 * torch.sin(.14 * cols + .35 * index)


def _stable_reset_fixture(args, qualified, frames):
    """Exercise real CUDA reset and substeps where contact order cannot dominate."""
    worlds = len(frames)
    active, untouched, fresh = [_make_env(args, worlds, qualified).batch for _ in range(3)]
    device, layout = active.device, active.layout

    def tensor(value):
        return torch.as_tensor(np.asarray(value), dtype=torch.float32, device=device)

    qpos0 = active.model.qpos0
    finger = tensor(qpos0[layout.finger_qpos]).expand(worlds, -1).clone()
    wrist = world_pose(tensor(qpos0[layout.wrist_qpos])).expand(worlds, -1, -1).clone()
    wrist[..., :3] = tensor([[-.7, 0., 1.3], [.7, 0., 1.3]])
    obj = world_pose(tensor(qpos0[layout.object_qpos])).expand(worlds, -1).clone()
    obj[:, :3] = tensor([0., .55, 1.5])
    lane_offsets = .006 * torch.arange(worlds, device=device)
    wrist[..., 1] += lane_offsets[:, None]
    obj[:, 1] += lane_offsets
    shifted_wrist, shifted_obj = wrist.clone(), obj.clone()
    shifted_wrist[..., 2] += .04
    shifted_obj[:, 2] += .04
    zeros = torch.zeros(worlds, 2, 6, device=device)
    object_zeros = torch.zeros(worlds, 6, device=device)
    all_worlds = torch.ones(worlds, dtype=torch.bool, device=device)

    def reset(batch, mask, wrist_target, object_target):
        with batch.stream():
            batch.reset(mask, finger, torch.zeros_like(finger), wrist_target, zeros, object_target, object_zeros)

    def step(batch, wrist_target):
        with batch.stream():
            with _capture_warp_contact_samples(batch) as rows:
                result = batch.step(Command(finger, wrist_target))
            return len(rows) == SUBSTEPS and not any(rows) and not bool((result.overflow | result.solver_failure).any())

    rows = []
    for chosen in ([3], [0, 1, 2], [1, 4, 7], []):
        mask = torch.as_tensor(np.isin(np.arange(worlds), chosen), device=device)
        reset(active, all_worlds, wrist, obj)
        reset(untouched, all_worlds, wrist, obj)
        reset(fresh, all_worlds, shifted_wrist, shifted_obj)
        # Different lane positions and clocks expose writes through an incorrect mask.
        for _ in range(2):
            free_active = step(active, wrist)
            free_untouched = step(untouched, wrist)
            if not (free_active and free_untouched):
                return dict(status="FAIL", reason="Isolated deterministic fixture generated unexpected contacts or overflow")
        before = _physics_snapshot(active)
        reset(active, mask, shifted_wrist, shifted_obj)
        after = _physics_snapshot(active)
        untouched_deltas = _masked_maxima(before, after, ~mask)
        selected_deltas = _masked_maxima(_physics_snapshot(fresh), after, mask)
        mixed = torch.where(mask[:, None, None], shifted_wrist, wrist).clone()
        mixed[..., 0] += .0005
        ordinary_goal, shifted_goal = wrist.clone(), shifted_wrist.clone()
        ordinary_goal[..., 0] += .0005
        shifted_goal[..., 0] += .0005
        no_contacts = all((step(active, mixed), step(untouched, ordinary_goal), step(fresh, shifted_goal)))
        result = _physics_snapshot(active)
        untouched_next = _masked_maxima(_physics_snapshot(untouched), result, ~mask)
        selected_next = _masked_maxima(_physics_snapshot(fresh), result, mask)
        immediate = all(value is not None and value <= RESET_STORAGE_ATOL
                        for group in (untouched_deltas, selected_deltas) for value in group.values())
        solved = all(value is not None and value <= 2e-5
                     for group in (untouched_next, selected_next) for value in group.values())
        rows.append(dict(mask_ids=list(chosen), present_original_scene=True, no_contacts=no_contacts,
                         unselected_storage_deltas=untouched_deltas, selected_vs_full_reset_storage_deltas=selected_deltas,
                         untouched_next_storage_deltas=untouched_next, selected_next_storage_deltas=selected_next,
                         status="PASS" if no_contacts and immediate and solved else "FAIL"))
    return dict(status="PASS" if all(row["status"] == "PASS" for row in rows) else "FAIL", rows=rows,
                next_integration_state_atol=2e-5, approach="physically separated original scene, all 10 substeps on CUDA")


def _same_trajectory_async_reset(args, qualified, frames):
    worlds = len(frames)
    horizon = 3
    env = _make_env(args, worlds, qualified, horizon=horizon)
    env.reset(frames)
    staged_mask = torch.tensor([False, True, False, True, False, True, False, True], device=env.device)
    clocks = []
    for tick in range(5):
        if tick == 1:
            env.reset(np.roll(frames, 1), staged_mask)
        original = env._reset
        witness = []

        def capture(mask, requested_frames):
            # This records the solved, committed action state immediately before
            # the actual reset mutates it. It performs no second physics solve.
            goal = env._goal(next_goal_index(env.progress, env.num_states))
            observed = observation(env._state, goal, env.history, env.batch.gravity())
            witness.append((mask.detach().clone(), _snapshot(env, observed)))
            return original(mask, requested_frames)

        env._reset = capture
        try:
            final = env.step(_actions(worlds, tick, env.device))
        finally:
            env._reset = original
        if len(witness) != 1:
            return dict(status="FAIL", reason=f"Expected one actual masked reset call at tick {tick}, got {len(witness)}")
        mask, before = witness[0]
        done = final.transition.done
        after = _snapshot(env, final.observation)
        untouched = _masked_maxima(before, after, ~done)
        terminal = _max_delta(final.terminal_observation, before["obs"])
        restarted = bool((env.progress.steps[done] == 0).all()) and bool((env.history.previous_action[done] == 0).all())
        restarted &= bool(torch.isin(env.progress.cursor[done], env.starts).all())
        same_done = bool(torch.equal(mask, done))
        accepted = (same_done and terminal is not None and terminal <= 1e-5 and restarted
                    and all(value is not None and value <= RESET_STORAGE_ATOL for value in untouched.values()))
        clocks.append(dict(tick=tick, finished_worlds=_np(done).nonzero()[0].tolist(),
                           timeout_worlds=_np(final.transition.truncated).nonzero()[0].tolist(), same_done=same_done,
                           terminal_vs_actual_pre_reset_max_abs=terminal, untouched_storage_deltas=untouched,
                           reset_cursor_history=restarted, passed=accepted))
    partial_finishes = {tuple(row["finished_worlds"]) for row in clocks if 0 < len(row["finished_worlds"]) < worlds}
    staggered = len(partial_finishes) >= 2
    return dict(status="PASS" if staggered and all(row["passed"] for row in clocks) else "FAIL", horizon=horizon,
                distinct_partial_finishes=len(partial_finishes), proof=staggered, rows=clocks)


@torch.inference_mode()
def partial_reset(args, qualified):
    worlds = 8
    active = _make_env(args, worlds, qualified)
    shadow = _make_env(args, worlds, qualified)
    frames = np.resize(qualified[np.linspace(0, len(qualified) - 1, min(worlds, len(qualified)), dtype=int)], worlds)
    shifted = np.roll(frames, 1)
    rows = []
    for chosen in ([3], [0, 1, 2], [1, 4, 7], []):
        mask = torch.as_tensor(np.isin(np.arange(worlds), chosen), device=active.device)
        obs = active.reset(frames)
        shadow_obs = shadow.reset(frames)
        for tick in range(2):
            action = _actions(worlds, tick, active.device)
            obs = active.step(action, auto_reset=False).observation
            shadow_obs = shadow.step(action, auto_reset=False).observation
        before = _snapshot(active, obs)
        repeatability = _masked_maxima(before, _snapshot(shadow, shadow_obs), torch.ones_like(mask))
        reset_obs = active.reset(shifted, mask)
        after = _snapshot(active, reset_obs)
        unaffected = _masked_maxima(before, after, ~mask)
        all_refs = shadow.reset(shifted)
        full_reset = _snapshot(shadow, all_refs)
        independent = _masked_maxima(full_reset, after, mask)
        # Use a freshly reset all-world replica to test selected-lane contacts.
        action = _actions(worlds, 2, active.device)
        moved = active.step(action, auto_reset=False)
        reset_next = shadow.step(action, auto_reset=False)
        selected_contact_and_state = _joint_output_equal(moved, reset_next, mask)
        # Reconstruct the untouched trajectory with two deterministic commands.
        shadow.reset(frames)
        for tick in range(2):
            shadow.step(_actions(worlds, tick, active.device), auto_reset=False)
        unreset_next = shadow.step(action, auto_reset=False)
        untouched_contact_and_state = _joint_output_equal(moved, unreset_next, ~mask)
        preserved = all(v is not None and v <= RESET_STORAGE_ATOL for v in unaffected.values())
        accurate = all(v is not None and v <= RESET_STORAGE_ATOL for v in independent.values())
        rows.append(dict(mask_ids=list(chosen), unselected_storage_deltas=unaffected,
                         selected_vs_full_reset_storage_deltas=independent,
                         same_warmup_without_partial_reset_deltas=repeatability,
                         immediate_storage_status="PASS" if preserved and accurate else "FAIL",
                         untouched_next_contact_and_state=untouched_contact_and_state,
                         selected_next_contact_and_state=selected_contact_and_state,
                         status="PASS" if preserved and accurate and selected_contact_and_state
                         and untouched_contact_and_state else "FAIL"))
    del active, shadow
    horizon = 3
    asynchronous = _make_env(args, worlds, qualified, horizon=horizon)
    witness = _make_env(args, worlds, qualified, horizon=horizon)
    asynchronous.reset(frames)
    witness.reset(frames)
    staged_mask = torch.tensor([False, True, False, True, False, True, False, True], device=asynchronous.device)
    clocks = []
    for tick in range(5):
        if tick == 1:
            asynchronous.reset(shifted, staged_mask)
            witness.reset(shifted, staged_mask)
        action = _actions(worlds, tick, asynchronous.device)
        final = asynchronous.step(action)
        manual = witness.step(action, auto_reset=False)
        done = final.transition.done
        same_done = torch.equal(done, manual.transition.done)
        same_final = _max_delta(final.terminal_observation, manual.observation)
        untouched = _max_delta(final.observation[~done], manual.observation[~done])
        restarted = bool((asynchronous.progress.steps[done] == 0).all()) and bool(
            (asynchronous.history.previous_action[done] == 0).all(),
        )
        clocks.append(dict(tick=tick, finished_worlds=_np(done).nonzero()[0].tolist(),
                           timeout_worlds=_np(final.transition.truncated).nonzero()[0].tolist(),
                           same_done=same_done, terminal_vs_no_auto_reset_max_abs=same_final,
                           untouched_observation_max_abs=untouched, reset_cursor_history=restarted,
                           passed=(same_done and same_final is not None and same_final <= 1e-5
                                   and untouched is not None and untouched <= 1e-5 and restarted)))
        witness.reset(asynchronous.progress.cursor, done)
    partial_finishes = {tuple(row["finished_worlds"]) for row in clocks if 0 < len(row["finished_worlds"]) < worlds}
    staggered = len(partial_finishes) >= 2
    comparison = dict(status="PASS" if all(r["status"] == "PASS" for r in rows) and staggered
                      and all(row["passed"] for row in clocks) else "FAIL", masks=rows,
                      asynchronous=dict(horizon=horizon, distinct_partial_finishes=len(partial_finishes),
                                        proof=staggered, rows=clocks))
    del asynchronous, witness
    deterministic = _stable_reset_fixture(args, qualified, frames)
    same_trajectory = _same_trajectory_async_reset(args, qualified, frames)
    storage = all(row["immediate_storage_status"] == "PASS" for row in rows)
    passed = storage and deterministic["status"] == "PASS" and same_trajectory["status"] == "PASS"
    return dict(status="PASS" if passed else "FAIL", worlds=worlds, atol=RESET_STORAGE_ATOL,
                reference_persistent_storage_status="PASS" if storage else "FAIL", deterministic_solver_fixture=deterministic,
                asynchronous=same_trajectory, contact_rich_independent_repeatability_diagnostic=comparison)


@contextmanager
def _smi_sampling(path):
    """Telemetry is sampled outside simulator calls by nvidia-smi."""
    process = None
    with path.open("w", encoding="utf-8") as file:
        try:
            process = subprocess.Popen([
                "nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits", "--loop-ms=250",
            ], stdout=file, stderr=subprocess.DEVNULL, text=True)
        except (FileNotFoundError, OSError):
            pass
        try:
            yield
        finally:
            if process is not None:
                process.terminate()
                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=4)


def _smi_report(path):
    data = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        try:
            index, capacity, utilization = map(int, (parts[0], parts[2], parts[3]))
        except ValueError:
            continue
        row = data.setdefault(index, dict(name=parts[1], memory=[], utilization=[]))
        row["memory"].append(capacity)
        row["utilization"].append(utilization)
    return {index: dict(name=row["name"], samples=len(row["memory"]),
                        max_total_used_mib=max(row["memory"]),
                        utilization_median_pct=float(np.median(row["utilization"])),
                        utilization_max_pct=max(row["utilization"])) for index, row in data.items()}


def _smi_process_vram_mib():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=4,
        )
        rows = [line.split(",") for line in result.stdout.splitlines()]
        memory = [int(v.strip()) for pid, v in rows if int(pid.strip()) == os.getpid()]
        return sum(memory) if memory else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


@contextmanager
def _capacity_probe(env):
    """Sample real GPU solver buffers before an auto-reset can clear them."""
    import warp as wp

    batch = env.batch
    peak = torch.zeros(3, dtype=torch.long, device=env.device)
    calls = batch._contacts
    with batch.stream():
        used_constraints = wp.to_torch(batch.data.nefc)

    def observed():
        value = calls()
        peak[0] = torch.maximum(peak[0], batch._nacon.reshape(-1).sum())
        peak[1] = torch.maximum(peak[1], used_constraints.max())
        peak[2] += value[-1].count_nonzero()
        return value

    batch._contacts = observed
    try:
        yield peak
    finally:
        batch._contacts = calls


@torch.inference_mode()
def benchmark(args, qualified, worlds, cycles, label, output):
    env = _make_env(args, worlds, qualified)
    env.reset()
    for tick in range(args.warmup):
        env.step(_actions(worlds, tick, env.device))
    _sync(args.device)
    timed_environment = torch.zeros(4, dtype=torch.long, device=env.device)
    max_depth = torch.zeros(3, device=env.device)
    log = output / f"nvidia_smi_{label}_{worlds}.csv"
    torch.cuda.reset_peak_memory_stats(args.device)
    with _smi_sampling(log), _capacity_probe(env) as peak:
        _sync(args.device)
        began = perf_counter()
        for tick in range(cycles):
            result = env.step(_actions(worlds, tick, env.device))
            timed_environment[0] += (~torch.isfinite(result.observation).all(-1)).count_nonzero()
            timed_environment[1] += (~torch.isfinite(result.reward.total)).count_nonzero()
            timed_environment[2] += result.transition.numerical_failure.count_nonzero()
            timed_environment[3] += result.transition.done.count_nonzero()
            max_depth = torch.maximum(max_depth, torch.stack(tuple(
                getattr(result.contacts, name + "_penetration").max() for name in ("object", "self", "cross")
            )))
        _sync(args.device)
        seconds = perf_counter() - began
    faults, capacity = _np(timed_environment).tolist(), _np(peak).tolist()
    cap = dict(configured_contacts_per_world=args.contacts, configured_constraints_per_world=args.constraints,
               allocated_global_contact_slots=len(env.batch._dist), max_observed_global_contacts=capacity[0],
               maximum_observed_constraints_per_world=capacity[1], overflow_world_substeps=capacity[2])
    depth = _np(max_depth)
    valid = faults[:3] == [0, 0, 0] and capacity[2] == 0 and np.isfinite(depth).all()
    return dict(status="PASS" if valid else "FAIL", worlds=worlds, cycles=cycles, elapsed_seconds=seconds,
                transitions=worlds * cycles, world_substeps=worlds * cycles * SUBSTEPS,
                control_transitions_s=worlds * cycles / seconds,
                physics_world_substeps_s=worlds * cycles * SUBSTEPS / seconds,
                observation_nonfinite_world_cycles=faults[0], reward_nonfinite_world_cycles=faults[1],
                numerical_failure_world_cycles=faults[2], completed_or_failed_episodes=faults[3],
                peak_object_self_cross_depth_m=[float(x) if np.isfinite(x) else None for x in depth],
                torch_peak_allocator_bytes=dict(allocated=torch.cuda.max_memory_allocated(args.device),
                                                reserved=torch.cuda.max_memory_reserved(args.device)),
                measured_process_vram_mib_after_time_window=_smi_process_vram_mib(),
                backend_precision=dict(warp_qpos=str(env.batch.qpos.dtype), warp_qvel=str(env.batch.qvel.dtype)),
                solver_contact=cap, smi_csv=log.name, smi_by_physical_gpu=_smi_report(log))


def _time_cuda(repeats, device, function):
    _sync(device)
    start = perf_counter()
    for _ in range(repeats):
        function()
    _sync(device)
    return (perf_counter() - start) / repeats


def _hot_path_transfers(env):
    """Profile only the three boxed calls. Trace capture and reporting stay outside."""
    from torch.profiler import ProfilerActivity, profile, record_function

    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            for i in range(3):
                actions = _actions(env.num_envs, i, env.device)
                with record_function("dexgym_d4_gpu_step"):
                    env.step(actions)
        names = [event.name for event in trace.events()]
        dtoh = [name for name in names if "memcpy" in name.lower()
                and ("dtoh" in name.lower() or "device to host" in name.lower())]
        scalars = [name for name in names if name == "aten::_local_scalar_dense"]
        return dict(status="PASS" if not dtoh and not scalars else "FAIL", profiled_steps=3,
                    device_to_host_copy_events=len(dtoh), host_scalar_extraction_events=len(scalars))
    except (AssertionError, RuntimeError) as error:
        return dict(status="BLOCKED", reason=f"CUDA profiling unavailable: {error}")


@torch.inference_mode()
def training_profile(args, qualified, worlds):
    env = _make_env(args, worlds, qualified)
    env.reset()
    prior = env.history
    step = env.step(_actions(worlds, 0, env.device), auto_reset=False)
    repeats = 40
    mask = (torch.arange(worlds, device=env.device) % 4) == 1
    frames = torch.full((worlds,), int(qualified[0]), device=env.device, dtype=torch.long)

    def measure_reward():
        reward(step.state, step.goal, step.contacts, step.action, prior, env.config.reward)

    def measure_obs():
        observation(env._state, env._goal(next_goal_index(env.progress, env.num_states)),
                    env.history, env.batch.gravity())

    def measure_partial():
        with env.batch.stream():
            env._reset(mask, frames)

    result = dict(
        status="PASS", worlds=worlds, repetitions=repeats,
        reward_seconds_per_call=_time_cuda(repeats, env.device, measure_reward),
        observation_seconds_per_call=_time_cuda(repeats, env.device, measure_obs),
        partial_reset_seconds_per_call=_time_cuda(repeats, env.device, measure_partial),
        partial_reset_count=int(mask.sum()), substeps_per_step=SUBSTEPS, native_model_physics_dt_s=PHYSICS_DT,
        profile_boundary="Focused mean synchronized CUDA times. Float32 physical state, reference and intermediates.",
    )
    env.reset()
    result["learner_hot_path_transfers"] = _hot_path_transfers(env)
    result["status"] = result["learner_hot_path_transfers"]["status"]
    return result


def ppo_update_timing(args, qualified, worlds):
    """Measure one disposable genuine RSL update after D4, separate from D5 training."""
    from rsl_rl.algorithms import PPO
    from rsl_rl.storage import RolloutStorage

    env = _make_env(args, worlds, qualified)
    config = PPOConfig()
    values = env.reset()
    obs = to_observation(values)
    actor, critic = make_models(values, config)
    actor.update_normalization(obs)
    critic.update_normalization(obs)
    storage = RolloutStorage("rl", worlds, config.rollout, obs, (52,), device=args.device)
    ppo = PPO(actor, critic, storage, learning_rate=config.learning_rate, num_learning_epochs=config.epochs,
              num_mini_batches=config.mini_batches, clip_param=config.clip_ratio, gamma=config.gamma,
              lam=config.gae_lambda, entropy_coef=config.entropy, max_grad_norm=config.max_grad_norm,
              schedule="adaptive", desired_kl=.016, device=args.device)
    before = [p.detach().clone() for p in actor.parameters()]
    faults = torch.zeros((), dtype=torch.bool, device=env.device)
    _sync(args.device)
    started = perf_counter()
    with torch.inference_mode():
        for _ in range(config.rollout):
            step = env.step(ppo.act(obs))
            obs = to_observation(step.observation)
            bootstrap = critic(to_observation(step.terminal_observation))
            corrected = timeout_corrected_rewards(step.reward.total, bootstrap, step.transition.truncated, config.gamma)
            ppo.process_env_step(obs, corrected, step.transition.done, {})
            faults |= step.transition.numerical_failure.any() | step.contacts.overflow.any()
        ppo.compute_returns(obs)
    _sync(args.device)
    collect = perf_counter() - started
    if bool(faults) or not bool(torch.isfinite(storage.advantages).all()):
        return dict(status="FAIL", reason="Actual GPU PPO timing rollout had nonfinite data or solver overflow",
                    num_worlds=worlds, rollout=config.rollout)
    started = perf_counter()
    ppo.update()
    _sync(args.device)
    update = perf_counter() - started
    changed = max(float((p.detach() - old).abs().max()) for p, old in zip(actor.parameters(), before, strict=True))
    return dict(status="PASS" if changed > 0 and np.isfinite(changed) else "FAIL",
                worlds=worlds, rollout=config.rollout, epochs=config.epochs, mini_batches=config.mini_batches,
                rollout_collection_seconds=collect, optimizer_update_seconds=update,
                actor_max_parameter_change=changed, saved_policy=False)


@torch.inference_mode()
def overflow_negative_control(args, qualified):
    """Deliberately undersize the real contact buffer, and require the D3 failure signal."""
    env = TrackingEnv(EnvConfig(num_envs=1, device=args.device, horizon=args.horizon, seed=args.seed,
                                 contacts_per_world=1, constraints_per_world=args.constraints),
                       reference_path=args.reference, qualified_frames=qualified)
    attempts = []
    for index in np.linspace(0, len(qualified) - 1, min(5, len(qualified)), dtype=int):
        start = int(qualified[index])
        env.reset(start)
        row = env.step(torch.zeros(1, 52, device=env.device), auto_reset=False)
        flagged = bool(row.contacts.overflow.any())
        raised = bool(row.transition.numerical_failure.any()) and bool(row.transition.failure.any())
        attempts.append(dict(start_frame=start, contact_overflow=flagged, numerical_failure=raised))
        if flagged and raised:
            return dict(status="PASS", global_contact_capacity=len(env.batch._dist), attempts=attempts)
    return dict(status="FAIL", global_contact_capacity=len(env.batch._dist), attempts=attempts)


def _package(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _safe(fn, *args):
    try:
        return fn(*args)
    except (ImportError, RuntimeError, ValueError, FloatingPointError) as error:
        message = f"{type(error).__name__}: {error}"
        status = ("BLOCKED" if isinstance(error, (ImportError, torch.OutOfMemoryError))
                  or "out of memory" in str(error).lower() else "FAIL")
        return dict(status=status, reason=message)


def execute(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        task="bimanual_hoi_s0_v1d_d4", reference=str(args.reference), rsi_qualification=str(args.qualification),
        seed=args.seed, velocity_convention="world linear m/s and world angular rad/s",
        physics_dt_s=PHYSICS_DT, control_dt_s=CONTROL_DT, substeps=SUBSTEPS, parity_tolerances=PARITY_LIMITS,
        reset_atol=RESET_STORAGE_ATOL, min_stability_worlds=MIN_STABILITY_WORLDS,
        min_stability_cycles=MIN_STABILITY_CYCLES, requested_scaling_worlds=args.counts,
        python=sys.version, platform=platform.platform(), native_mujoco=mujoco.__version__,
        torch=torch.__version__, warp=_package("warp-lang"), mujoco_warp_version=_package("mujoco-warp"),
        rsl_rl_version=_package("rsl-rl-lib"), available_cuda=torch.cuda.is_available(), cuda_runtime=torch.version.cuda,
        chosen_device=args.device, requested_sections=args.sections,
        contact_buffers=dict(contacts_per_world=args.contacts, constraints_per_world=args.constraints),
    )
    _write(output / "validation_contract.json", manifest)
    if not torch.cuda.is_available() or torch.device(args.device).type != "cuda":
        result = dict(status="BLOCKED", reason="D4 requires the actual CUDA Warp backend")
        _write(output / "d4_acceptance.json", result)
        return result
    native_starts = start_ids(args.qualification, args.horizon, "cpu", args.reference)
    warp_starts = start_ids(args.qualification, args.horizon, args.device, args.reference)
    if not len(warp_starts):
        result = dict(status="BLOCKED", reason="The frozen RSI report has no qualified Warp starts")
        _write(output / "d4_acceptance.json", result)
        return result
    reports, scale, capacity = {}, [], {}

    def record(name, result, filename):
        reports[name] = result["status"]
        _write(output / filename, result)
        detail = result.get("reason", f'{result.get("transitions", "")}')
        print(f"D4 {name}: {result['status']} {detail}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    if "correctness" in args.sections:
        record("correctness", _safe(correctness, args, native_starts, warp_starts), "gpu_correctness.json")
    if "partial-reset" in args.sections:
        record("partial-reset", _safe(partial_reset, args, warp_starts), "partial_reset_validation.json")
    if "stability" in args.sections:
        stable = _safe(benchmark, args, warp_starts, MIN_STABILITY_WORLDS, args.stability_cycles, "stability", output)
        if stable["status"] == "PASS" and args.stability_cycles < MIN_STABILITY_CYCLES:
            stable["status"] = "FAIL"
            stable["reason"] = f"Stable but ran fewer than {MIN_STABILITY_CYCLES} control cycles"
        record("stability", stable, "gpu_stability_validation.json")
        capacity["stability"] = stable.get("solver_contact")
    if "scaling" in args.sections:
        for worlds in args.counts:
            run = _safe(benchmark, args, warp_starts, worlds, args.benchmark_cycles, "scaled", output)
            run.setdefault("worlds", worlds)
            scale.append(run)
            _write(output / "gpu_scaling_benchmark.json", dict(rows=scale))
            print(f"D4 scaling {worlds}: {run['status']} {run.get('control_transitions_s', run.get('reason', ''))}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        good = [r for r in scale if r["status"] == "PASS"]
        if good:
            best = max(good, key=lambda row: row["control_transitions_s"])
            selection = dict(selected_num_envs=best["worlds"], peak_observed_worlds=max(r["worlds"] for r in good),
                             reason="highest measured in-benchmark control transition throughput among zero-fault rows",
                             candidate_control_transitions_s=best["control_transitions_s"])
        else:
            selection = dict(selected_num_envs=None, peak_observed_worlds=None, reason="all probes failed")
        successful = bool(good) and all(r["status"] in {"PASS", "BLOCKED"} for r in scale)
        record("scaling", dict(status="PASS" if successful else "FAIL", rows=scale, **selection),
               "gpu_scaling_benchmark.json")
        capacity["scaling"] = {r["worlds"]: r.get("solver_contact") for r in scale}
    else:
        selection = dict(selected_num_envs=None)
    if "overflow" in args.sections:
        overflow = _safe(overflow_negative_control, args, warp_starts)
        reports["overflow"] = overflow["status"]
        capacity["negative_control"] = overflow
    if capacity:
        _write(output / "contact_buffer_report.json", capacity)
    if "profile" in args.sections:
        preferred = args.profile_worlds or selection["selected_num_envs"] or MIN_STABILITY_WORLDS
        timing = _safe(training_profile, args, warp_starts, preferred)
        if args.profile_ppo:
            if all(reports.get(name) == "PASS" for name in ("correctness", "partial-reset", "stability", "scaling", "overflow")):
                timing["ppo"] = _safe(ppo_update_timing, args, warp_starts, preferred)
            else:
                timing["ppo"] = dict(status="BLOCKED", reason="Complete successful D4 gates before disposable PPO timing")
            reports["ppo_profile"] = timing["ppo"]["status"]
        else:
            timing["ppo"] = dict(status="DEFERRED", reason="Use --profile-ppo after D4 or use measured D5 timings")
        record("profile", timing, "training_env_profile.json")
    full = all(name in reports for name in ("correctness", "partial-reset", "stability", "scaling", "overflow", "profile"))
    required_scales = set(SCALING_WORLDS).issubset(args.counts)
    status = ("FAIL" if "FAIL" in reports.values() else "BLOCKED"
              if "BLOCKED" in reports.values() or not full or not required_scales else "PASS")
    result = dict(status=status, sections=reports, full_scope=full and required_scales,
                  selection=selection, evaluated_stability_worlds=MIN_STABILITY_WORLDS,
                  evaluated_stability_cycles=args.stability_cycles)
    _write(output / "d4_acceptance.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE_PATH)
    parser.add_argument("--qualification", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--seed", type=int, default=633)
    parser.add_argument("--contacts", type=int, default=128)
    parser.add_argument("--constraints", type=int, default=512)
    parser.add_argument("--counts", type=int, nargs="+", default=SCALING_WORLDS)
    parser.add_argument("--benchmark-cycles", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--stability-cycles", type=int, default=MIN_STABILITY_CYCLES)
    choices = ("correctness", "partial-reset", "stability", "scaling", "overflow", "profile")
    parser.add_argument("--sections", nargs="+", choices=choices, default=choices)
    parser.add_argument("--profile-worlds", type=int)
    parser.add_argument("--profile-ppo", action="store_true")
    args = parser.parse_args()
    if min((*args.counts, args.benchmark_cycles, args.stability_cycles)) < 1:
        parser.error("World counts and measured cycle budgets must be positive")
    return 0 if execute(args)["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
