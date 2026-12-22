"""Deterministic CPU-oracle tests for the V1-D action and task contract."""

import hashlib
import os
from dataclasses import asdict, replace
from math import exp, pi, sqrt
from pathlib import Path

import numpy as np
import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.assets.build_assets import ACTUATOR_BINDINGS
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import (
    ACTION_DIM,
    NORMAL_GRAVITY_STAGES,
    OBSERVATION_DIM,
    OBSERVATION_GROUPS,
    ActionHistory,
    ActionScales,
    Command,
    ContactSummary,
    HandObjectTerminationConfig,
    ReferenceFallbackActionScales,
    RewardConfig,
    TerminationConfig,
    TrackingGoal,
    TrackingState,
    advance,
    aggregate_contact_substeps,
    commit_history,
    contact_termination_mask,
    decode_action,
    exp_so3,
    next_goal_index,
    observation,
    orientation_error,
    promote,
    reset_history,
    reset_progress,
    reward,
    termination_from_dict,
    trajectory_twist,
    validate_reference_binding,
)


def _fixture(n=1):
    q = torch.zeros(n, 40, dtype=torch.float64)
    wrist = q.new_zeros((n, 2, 7))
    wrist[..., 0] = torch.tensor([-0.1, 0.1], dtype=q.dtype)
    wrist[..., 6] = 1.0
    obj = q.new_zeros((n, 7))
    obj[:, 2] = 0.5
    obj[:, 6] = 1.0
    points = wrist[..., :3].unsqueeze(-2).expand(n, 2, 21, 3).clone()
    points[..., 1] = torch.linspace(0.0, 0.08, 21, dtype=q.dtype)
    mask = torch.zeros(n, 2, 6, dtype=torch.bool)
    mask[:, :, 1:3] = True
    state = TrackingState(q, q.clone(), wrist, q.new_zeros((n, 2, 6)), obj, q.new_zeros((n, 6)), points,
                          q.new_zeros((n, 2, 6)))
    goal = TrackingGoal(q.clone(), wrist.clone(), obj.clone(), state.object_twist.clone(), points.clone())
    flags = torch.zeros(n, dtype=torch.bool)
    contacts = ContactSummary(mask.to(q.dtype), q.new_zeros((n, 2, 6)), q.new_zeros(n), q.new_zeros(n),
                              q.new_zeros(n), flags, flags.clone())
    return state, goal, contacts


def _decode(state, goal, raw=None, *, history=None, scales=ActionScales(), bounds=(-2.0, 2.0)):
    if raw is None:
        raw = state.finger_q.new_zeros((len(state.finger_q), ACTION_DIM))
    if history is None:
        history = reset_history(state)
    limits = tuple(state.finger_q.new_full((40,), val) for val in bounds)
    return decode_action(raw, goal, history, *limits, scales=scales)


def test_reference_mapping_rejects_swapped_hands_and_joints():
    joints = tuple(f"joint_{i}" for i in range(40))
    validate_reference_binding(joints, joints, ("left", "right"))
    with pytest.raises(ValueError, match="hand order"):
        validate_reference_binding(joints, joints, ("right", "left"))
    with pytest.raises(ValueError, match="joint order"):
        validate_reference_binding(joints[20:] + joints[:20], joints, ("left", "right"))


def test_all_52_input_channels_map_to_only_the_declared_coordinate():
    state, goal, _ = _fixture(52)
    raw = torch.eye(52, dtype=state.finger_q.dtype) * 0.1
    decoded = _decode(state, goal, raw)
    finger = decoded.requested.finger_q - goal.finger_q
    xyz = decoded.requested.wrist_pose[..., :3] - goal.wrist_pose[..., :3]
    rotation = orientation_error(goal.wrist_pose[..., 3:], decoded.requested.wrist_pose[..., 3:])
    mapped = torch.cat((finger / .25, xyz.flatten(1) / .02, rotation.flatten(1) / (pi / 18)), dim=-1)
    torch.testing.assert_close(mapped, raw, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(decoded.raw_action, raw)


def test_wrist_translation_and_rotation_are_reference_local_right_multiplications():
    state, goal, _ = _fixture()
    wrist = goal.wrist_pose.clone()
    wrist[:, 0, 3:] = wrist.new_tensor([0., 0., 1 / sqrt(2), 1 / sqrt(2)])
    goal = replace(goal, wrist_pose=wrist)
    raw = state.finger_q.new_zeros((1, 52))
    raw[:, 40] = 1.
    raw[:, 46] = 1.
    request = _decode(state, goal, raw).requested.wrist_pose
    torch.testing.assert_close(request[0, 0, :3] - wrist[0, 0, :3], wrist.new_tensor([0., .02, 0.]))
    half_x, half_z = torch.tensor([pi / 36, pi / 4], dtype=wrist.dtype)
    sx, cx, sz, cz = half_x.sin(), half_x.cos(), half_z.sin(), half_z.cos()
    expected = torch.stack((cz * sx, sz * sx, sz * cx, cz * cx))
    torch.testing.assert_close(request[0, 0, 3:], expected)
    torch.testing.assert_close(request[:, 1], wrist[:, 1])


def test_zero_action_tracks_feasible_reference_and_caps_radial_limits():
    state, goal, _ = _fixture()
    target = goal.wrist_pose.clone()
    target[..., 0] += .001
    goal = replace(goal, finger_q=goal.finger_q + .10, wrist_pose=target)
    decoded = _decode(state, goal)
    torch.testing.assert_close(decoded.issued.finger_q, goal.finger_q)
    torch.testing.assert_close(decoded.issued.wrist_pose, goal.wrist_pose)
    raw = state.finger_q.new_full((1, 52), 7.)
    limited = _decode(state, goal, raw, bounds=(-.2, .2))
    torch.testing.assert_close(limited.raw_action, raw)
    assert limited.issued.finger_q.max() == .2
    assert limited.requested.finger_q.max() == .35
    p = limited.requested.wrist_pose[..., :3] - goal.wrist_pose[..., :3]
    rot = orientation_error(goal.wrist_pose[..., 3:], limited.requested.wrist_pose[..., 3:])
    torch.testing.assert_close(p.norm(dim=-1), p.new_full((1, 2), .02))
    torch.testing.assert_close(rot.norm(dim=-1), rot.new_full((1, 2), pi / 18))
    torch.testing.assert_close(limited.bounded_action[:, 40:46].reshape(1, 2, 3).norm(dim=-1), p.new_ones((1, 2)))


def test_frozen_reference_zero_action_reaches_every_next_control_target():
    root = Path(__file__).resolve().parents[2]
    path = root / "data/hoi/processed/remote_control_0820_take01/reference.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "703f43756d434611830e93815ea4b015bf48adb7e6e7dacf8ce55d3a4c5fdf33"
    )
    with np.load(path, allow_pickle=False) as ref:
        names = tuple(binding[3] for binding in ACTUATOR_BINDINGS)
        validate_reference_binding(ref["joint_names"].tolist(), names, ref["hand_order"].tolist())
        q, wrist, obj, obj_twist, keypoints = (
            torch.tensor(ref[name].copy(), dtype=torch.float64) for name in (
                "q_ref", "wrist_pose_ref", "object_pose_ref", "object_twist_ref", "hand_points_ref",
            )
        )
        initial_twist = torch.as_tensor(ref["wrist_twist_ref"][[0]].copy(), dtype=wrist.dtype)
    assert q.shape == (1233, 40) and wrist.shape == (1233, 2, 7)
    goal = TrackingGoal(q[1:], wrist[1:], obj[1:], obj_twist[1:], keypoints[1:])
    twist = torch.cat((initial_twist, trajectory_twist(wrist[:-2], wrist[1:-1])), dim=0)
    zeros = q.new_zeros((len(q) - 1, ACTION_DIM))
    history = ActionHistory(Command(q[:-1], wrist[:-1]), twist, zeros, zeros)
    scene = os.environ.get("DEXGYM_V1D_REMOTE_SCENE")
    if scene:
        import mujoco

        model = mujoco.MjModel.from_xml_path(scene)
        joint_range = np.array([model.joint(name).range for name in names])
        actuator_range = np.array([model.actuator(binding[4]).ctrlrange for binding in ACTUATOR_BINDINGS])
        lower = q.new_tensor(np.maximum(joint_range[:, 0], actuator_range[:, 0]))
        upper = q.new_tensor(np.minimum(joint_range[:, 1], actuator_range[:, 1]))
    else:
        lower, upper = q.new_full((40,), -torch.inf), q.new_full((40,), torch.inf)
    decoded = decode_action(zeros, goal, history, lower, upper)
    assert not decoded.command_infeasible.any()
    issued = decoded.issued
    torch.testing.assert_close(issued.finger_q, q[1:], rtol=0, atol=1e-10)
    torch.testing.assert_close(issued.wrist_pose[..., :3], wrist[1:, ..., :3], rtol=0, atol=1e-10)
    emitted = orientation_error(issued.wrist_pose[..., 3:], wrist[1:, ..., 3:]).norm(dim=-1)
    assert emitted.max() < 1e-10


def test_wrist_speed_and_acceleration_caps_and_issued_history():
    state, goal, _ = _fixture()
    scales = ActionScales(linear_speed=.15, angular_speed=1., linear_acceleration=1., angular_acceleration=5.)
    history = reset_history(state)
    raw = state.finger_q.new_ones((1, 52))
    for j in range(8):
        decoded = _decode(state, goal, raw * (-1 if j > 3 else 1), history=history, scales=scales)
        assert not decoded.command_infeasible.any()
        twist = trajectory_twist(history.previous_command.wrist_pose, decoded.issued.wrist_pose)
        torch.testing.assert_close(twist, decoded.issued_wrist_twist)
        delta = (twist - history.previous_wrist_twist) / .02
        assert twist[..., :3].norm(dim=-1).max() <= scales.linear_speed + 1e-10
        assert twist[..., 3:].norm(dim=-1).max() <= scales.angular_speed + 1e-10
        assert delta[..., :3].norm(dim=-1).max() <= scales.linear_acceleration + 1e-10
        assert delta[..., 3:].norm(dim=-1).max() <= scales.angular_acceleration + 1e-10
        old = history
        history = commit_history(old, decoded)
        torch.testing.assert_close(history.previous_previous_action, old.previous_action)


def test_infeasible_left_wrist_translation_and_rotation_reject_only_affected_worlds():
    state, goal, contacts = _fixture(3)
    prior_pose = state.wrist_pose.clone()
    target = goal.wrist_pose.clone()
    prior_twist = state.wrist_twist.clone()
    prior_pose[0, 0, 0] = .020
    target[0, 0, 0] = -.010
    prior_twist[0, 0, 0] = .60
    # The fastest allowed reversal reaches x >= 16 mm, beyond the reference envelope edge at 10 mm.
    min_reachable_x = prior_pose[0, 0, 0] + .02 * (prior_twist[0, 0, 0] - 40.0 * .02)
    assert min_reachable_x > target[0, 0, 0] + .020
    spin = state.finger_q.new_tensor([0., 0., .17])
    prior_pose[1, 0, 3:] = exp_so3(spin)
    target[1, 0, 3:] = exp_so3(spin.new_tensor([0., 0., -.10]))
    prior_twist[1, 0, 5] = 6.
    # Angular acceleration allows at most a 5.2 rad/s change, leaving forward motion on the wrong side.
    assert .17 + .02 * (.8) + .10 > pi / 18
    goal = replace(goal, wrist_pose=target)
    history = replace(reset_history(state), previous_command=Command(state.finger_q, prior_pose),
                      previous_wrist_twist=prior_twist)
    decoded = _decode(state, goal, history=history)
    assert decoded.command_infeasible.tolist() == [True, True, False]
    distance = (decoded.issued.wrist_pose[..., :3] - target[..., :3]).norm(dim=-1)
    angle = orientation_error(target[..., 3:], decoded.issued.wrist_pose[..., 3:]).norm(dim=-1)
    assert (distance <= .02 + 1e-10).all() and (angle <= pi / 18 + 1e-10).all()
    res = advance(reset_progress(torch.zeros(3, dtype=torch.long)), state, goal, contacts,
                  horizon=50, command_infeasible=decoded.command_infeasible)
    assert res.failure.tolist() == [True, True, False] and not res.numerical_failure.any()
    assert reward(state, goal, contacts, decoded, history).total[:2].tolist() == [0., 0.]


def test_rate_limited_translation_can_be_safely_projected_back_into_reference_ball():
    state, goal, _ = _fixture()
    prior_pose, target, prior_twist = state.wrist_pose.clone(), goal.wrist_pose.clone(), state.wrist_twist.clone()
    prior_pose[0, 0, :2] = prior_pose.new_tensor([.00573401, -.00221948])
    target[0, 0, :2] = target.new_tensor([.02758882, .0049528])
    prior_twist[0, 0, :2] = prior_twist.new_tensor([-.54586633, .51432475])
    raw = state.finger_q.new_zeros((1, 52))
    raw[0, 40:42] = raw.new_tensor([-.69511384, .68258561])
    goal = replace(goal, wrist_pose=target)
    history = replace(reset_history(state), previous_command=Command(state.finger_q, prior_pose),
                      previous_wrist_twist=prior_twist)
    decoded = _decode(state, goal, raw, history=history)
    assert decoded.command_infeasible.tolist() == [False]
    position = decoded.issued.wrist_pose[0, 0, :3]
    torch.testing.assert_close(position, position.new_tensor([.00897815, .01227693, 0.]), atol=1e-7, rtol=0.)
    assert (position - target[0, 0, :3]).norm() <= .020 + 1e-10
    v = (position - prior_pose[0, 0, :3]) / .02
    assert v.norm() <= .75 and (v - prior_twist[0, 0, :3]).norm() <= .80


def test_observations_are_finite_fixed_order_and_contain_world_gravity():
    state, goal, _ = _fixture(3)
    history = reset_history(state)
    gravity = state.finger_q.new_tensor([[0., 0., -9.81], [0., 0., -4.905], [0., 0., -9.81]])
    obs = observation(state, goal, history, gravity)
    assert obs.shape == (3, OBSERVATION_DIM) == (3, 757)
    assert torch.isfinite(obs).all()
    assert sum(size for _, size in OBSERVATION_GROUPS) == obs.shape[1]
    torch.testing.assert_close(obs[:, :40], state.finger_q)
    torch.testing.assert_close(obs[:, -3:], gravity)
    torch.testing.assert_close(obs[0], obs[2])
    corrupt = state.finger_q.clone()
    corrupt[0, 0] = float('nan')
    assert torch.isfinite(observation(replace(state, finger_q=corrupt), goal, history, gravity)).all()


def test_observation_exposes_history_that_changes_acceleration_reward():
    state, goal, contacts = _fixture()
    initial = reset_history(state)
    changed = replace(initial, previous_previous_action=torch.ones_like(initial.previous_action))
    gravity = state.finger_q.new_tensor([0.0, 0.0, -9.81])
    baseline_observation = observation(state, goal, initial, gravity)
    changed_observation = observation(state, goal, changed, gravity)
    difference = changed_observation - baseline_observation
    start = OBSERVATION_DIM - 3 - ACTION_DIM
    assert torch.count_nonzero(difference) == ACTION_DIM
    torch.testing.assert_close(difference[:, start:start + ACTION_DIM], -torch.ones_like(initial.previous_action))
    action = _decode(state, goal)
    before = reward(state, goal, contacts, action, initial)
    after = reward(state, goal, contacts, action, changed)
    assert before.total.item() == pytest.approx(1.0)
    assert after.total.item() == pytest.approx(0.996)


def test_pose_tracking_uses_object_and_hand_once():
    state, goal, contacts = _fixture()
    history = reset_history(state)
    decoded = _decode(state, goal)
    r = reward(state, goal, contacts, decoded, history)
    assert r.object_tracking.item() == 1.0
    assert r.hand_tracking.item() == 1.0
    assert r.total.item() == pytest.approx(1.0)
    moved = state.object_pose.clone()
    moved[:, 2] += .03
    r = reward(replace(state, object_pose=moved), goal, contacts, decoded, history)
    assert r.object_tracking.item() == pytest.approx(exp(-1))
    assert r.total.item() == pytest.approx(.65 * r.object_tracking.item() + .35 * r.hand_tracking.item())


def test_weighted_object_reward_changes_only_the_object_score():
    state, goal, contacts = _fixture()
    live = state.object_pose.clone()
    live[:, 0] += .03
    live[:, 3:] = exp_so3(live.new_tensor([[2 * pi / 9, 0., 0.]]))
    twist = state.object_twist.clone()
    twist[:, 0], twist[:, 3] = .60, 12.
    state = replace(state, object_pose=live, object_twist=twist)
    history, decoded = reset_history(state), _decode(state, goal)
    baseline = reward(state, goal, contacts, decoded, history)
    weights = (.35, .45, .10, .10)
    additive = reward(state, goal, contacts, decoded, history, RewardConfig(object_term_weights=weights))
    expected = sum(weight * exp(-error) for weight, error in zip(weights, (1, 2, 3, 4), strict=True))
    assert baseline.object_tracking.item() == pytest.approx(exp(-10))
    assert additive.object_tracking.item() == pytest.approx(expected)
    torch.testing.assert_close(additive.hand_tracking, baseline.hand_tracking)
    torch.testing.assert_close(additive.regularization, baseline.regularization)
    assert (additive.total - baseline.total).item() == pytest.approx(.65 * (expected - exp(-10)))


def test_contacts_do_not_shape_reward_but_physical_faults_terminate():
    state, goal, contacts = _fixture()
    history = reset_history(state)
    decoded = _decode(state, goal)
    far = state.surface_distance.clone()
    far[:, 0, 2] = -.025
    released = replace(contacts, fraction=torch.zeros_like(contacts.fraction),
                       peak_normal_force=torch.full_like(contacts.peak_normal_force, 80.),
                       object_penetration=torch.full_like(contacts.object_penetration, .01))
    baseline = reward(state, goal, contacts, decoded, history)
    changed = reward(replace(state, surface_distance=far), goal, released, decoded, history)
    torch.testing.assert_close(changed.total, baseline.total)
    assert set(changed.regularizers) == {"action_rate", "action_acceleration", "wrist_residual", "finger_boundary"}
    progress = reset_progress(torch.zeros(1, dtype=torch.long))
    assert not advance(progress, state, goal, released, 50).done.any()
    harmful = replace(released, object_penetration=torch.full_like(contacts.object_penetration, .03))
    assert advance(progress, state, goal, harmful, 50).failure.all()


def test_hand_object_peak_above_three_mm_terminates_on_this_control():
    state, goal, contacts = _fixture(n=5)
    contacts = replace(contacts,
                       object_penetration=state.finger_q.new_tensor([.002999, .003, .003001, 0., 0.]),
                       self_penetration=state.finger_q.new_tensor([.004, 0., 0., .026, 0.]),
                       cross_penetration=state.finger_q.new_tensor([0., .004, 0., 0., .026]))
    cfg = HandObjectTerminationConfig()
    progress = reset_progress(torch.zeros(5, dtype=torch.long))
    outcome = advance(progress, state, goal, contacts, 50, config=cfg)
    assert outcome.failure.tolist() == [False, False, True, True, True]
    assert torch.equal(outcome.failure, contact_termination_mask(contacts, cfg))
    assert not outcome.truncated.any()
    assert not outcome.bootstrap[2]
    assert outcome.progress.steps[2] == 1
    assert advance(progress, state, goal, contacts, 50).failure.tolist() == [False, False, False, True, True]
    assert "hand_object_penetration_m" not in asdict(TerminationConfig())
    assert termination_from_dict(asdict(cfg)) == cfg


def test_wrist_residual_ramp_only_applies_to_initial_prefix_of_frame_zero_episodes():
    state, goal, _ = _fixture(n=4)
    progress = replace(reset_progress(torch.tensor([0, 4, 8, 99])), steps=torch.tensor([0, 4, 8, 0]))
    raw = state.finger_q.new_zeros(4, ACTION_DIM)
    raw[:, 40] = 1.0
    raw[:, 46] = .5
    lower = state.finger_q.new_full((40,), -2.)
    upper = -lower
    decoded = decode_action(raw, goal, reset_history(state), lower, upper,
                            ReferenceFallbackActionScales(first_frame_wrist_ramp=8), progress=progress)
    torch.testing.assert_close(decoded.bounded_action[:, 40], raw.new_tensor([0., .5, 1., 1.]))
    torch.testing.assert_close(decoded.bounded_action[:, 46], raw.new_tensor([0., .25, .5, .5]))
    assert not decoded.command_infeasible.any()


def test_convex_contact_pieces_are_unioned_per_substep_and_wrong_side_stays_distinct():
    ids = torch.tensor([[[2, 2, 8, -1, 5], [2, 2, 8, -1, 5]]])
    force = torch.tensor([[[.2, .4, .3, 99., 11.], [.01, .02, .25, 99., 11.]]], dtype=torch.float64)
    distance = torch.tensor([[[-.001, -.001, -.002, -.002, .015]]], dtype=force.dtype).expand_as(force)
    fraction, peak = aggregate_contact_substeps(ids, distance, force)
    assert fraction[0, 0, 2] == .5 and peak[0, 0, 2] == .4
    assert fraction[0, 1, 2] == 1 and peak[0, 1, 2] == .3
    assert fraction.sum() == 1.5
    assert peak[0, 0, 0] == 0 and peak[0, 0, 5] == 0

    split_force = torch.tensor([[[.03, .025]]])
    split_regions = torch.tensor([[[2, 2]]])
    split_fraction, split_peak = aggregate_contact_substeps(split_regions, torch.zeros_like(split_force), split_force)
    assert split_fraction[0, 0, 2] == 1 and split_fraction.sum() == 1
    assert split_peak[0, 0, 2].item() == pytest.approx(.03)


def test_timebase_final_goal_and_timeout_gae_semantics():
    state, goal, contacts = _fixture(2)
    progress = reset_progress(torch.tensor([1231, 0]))
    assert next_goal_index(progress).tolist() == [1232, 1]
    result = advance(progress, state, goal, contacts, 1)
    assert result.progress.cursor.tolist() == [1232, 1]
    assert result.progress.steps.tolist() == [1, 1]
    assert result.reference_end.tolist() == [True, False]
    assert result.truncated.tolist() == [False, True]
    assert result.terminated.tolist() == [True, False]
    assert result.continue_advantage.tolist() == [False, False]
    values = torch.tensor([5., 5.])
    td = torch.tensor([1., 1.]) + .99 * result.bootstrap * values - torch.tensor([2., 2.])
    torch.testing.assert_close(td, torch.tensor([-1., 3.95]))


def test_failure_samples_do_not_look_like_timeouts_and_regularizers_are_finite():
    state, goal, contacts = _fixture(2)
    object_pose = state.object_pose.clone()
    object_pose[0, 2] += .2
    object_pose[1, 2] = float('nan')
    state = replace(state, object_pose=object_pose)
    progress = reset_progress(torch.tensor([100, 100]))
    for _ in range(9):
        result = advance(progress, state, goal, contacts, 100)
        progress = result.progress
        assert result.failure.tolist() == [False, True]
    final = advance(progress, state, goal, contacts, 10)
    assert final.failure.tolist() == [True, True]
    assert not final.truncated.any()
    assert final.numerical_failure.tolist() == [False, True]
    raw_action = torch.zeros(2, 52)
    raw_action[0, 20] = float('nan')
    assert advance(progress, state, goal, contacts, 100, raw_action=raw_action).numerical_failure.all()
    decoded = _decode(state, goal)
    r = reward(state, goal, contacts, decoded, reset_history(state))
    assert torch.isfinite(r.total).all() and r.total[1] == 0


def test_partial_reset_history_cursors_and_world_object_targets_are_isolated():
    state, goal, contacts = _fixture(3)
    prior = reset_progress(torch.tensor([100, 200, 300]))
    old = advance(prior, state, goal, contacts, 100).progress
    mask = torch.tensor([True, False, True])
    new = reset_progress(torch.tensor([20, 0, 30]), old, mask)
    assert new.cursor.tolist() == [20, 201, 30]
    assert new.steps.tolist() == [0, 1, 0]
    history = reset_history(state)
    target = goal.object_pose.clone()
    raw = state.finger_q.new_full((3, 52), .1)
    issued = _decode(state, goal, raw)
    past = commit_history(history, issued)
    reset = reset_history(state, past, mask)
    torch.testing.assert_close(reset.previous_command.finger_q[1], past.previous_command.finger_q[1])
    torch.testing.assert_close(reset.previous_action[1], past.previous_action[1])
    assert not reset.previous_action[mask].any()
    torch.testing.assert_close(target, goal.object_pose)
    assert {'wrist_pose', 'finger_q'} == set(issued.issued.__dataclass_fields__)


def test_curriculum_needs_qualification_evidence():
    assert all(stage.gravity_multiplier == 1. for stage in NORMAL_GRAVITY_STAGES)
    observed = dict(improved_over_zero=True, numerically_valid=True, physical_and_bounded=True)
    assert promote(NORMAL_GRAVITY_STAGES, 0, completed=8, evaluated=10, **observed) == 1
    assert promote(NORMAL_GRAVITY_STAGES, 0, completed=7, evaluated=10, **observed) == 0
    assert promote(NORMAL_GRAVITY_STAGES, 0, completed=0, evaluated=0, **observed) == 0


def test_round3_only_relaxes_orientation_inside_the_audited_schedule():
    state, goal, _ = _fixture(5)
    pose = state.object_pose.clone()
    pose[:, 3:] = exp_so3(pose.new_tensor([[0, 0, np.deg2rad(value)] for value in (120, 120, 160, 160, 0)]))
    pose[4, 0] = 0.2
    state = replace(state, object_pose=pose)
    progress = reset_progress(torch.tensor([4, 5, 5, 5, 5]))
    progress = replace(progress, rotation_failure_steps=torch.tensor([9, 9, 18, 19, 0]),
                       position_failure_steps=torch.tensor([0, 0, 0, 0, 9]))
    active = torch.zeros(30, dtype=torch.bool)
    active[6:27] = True
    result = advance(progress, state, goal, None, 29, num_states=30, orientation_relaxation=active)
    assert result.failure.tolist() == [True, False, False, True, True]
    assert result.progress.rotation_failure_steps.tolist() == [10, 0, 19, 20, 0]


def test_round3_contact_guidance_changes_only_audited_reward_rows():
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import REWARD_CONFIG

    state, goal, contacts = _fixture(3)
    twist = state.object_twist.clone()
    twist[:, 5] = REWARD_CONFIG.angular_velocity_rad_s
    state = replace(state, object_twist=twist)
    history = reset_history(state)
    config = REWARD_CONFIG
    action = _decode(state, goal, history=history)
    baseline = reward(state, goal, contacts, action, history, config)
    phase = torch.tensor([False, True, True])
    bonus = twist.new_tensor([0., .05, 0.], requires_grad=True)
    guided = reward(state, goal, contacts, action, history, config, contact_guidance=(phase, bonus))
    expected = twist.new_tensor([config.object_weight * (.8 + .2 * exp(-1.) - (.9 + .1 * exp(-1.)))])
    torch.testing.assert_close(guided.total - baseline.total, torch.cat((expected * 0., expected + .05, expected)))
    torch.testing.assert_close(guided.hand_tracking, baseline.hand_tracking)
    torch.testing.assert_close(guided.regularization, baseline.regularization)
    guided.total.sum().backward()
    torch.testing.assert_close(bonus.grad, torch.ones_like(bonus))


def test_grip_squeeze_moves_the_command_but_not_the_tracking_target():
    import torch
    from dexgym.tasks.direct.bimanual_hoi_s0.mdp import TrackingGoal

    q = torch.zeros(2, 40)
    plain = TrackingGoal(q, None, None, None, None)
    pressed = TrackingGoal(q, None, None, None, None, finger_squeeze=torch.full((2, 40), .1))
    assert torch.equal(plain.finger_command, q)
    assert torch.equal(pressed.finger_command, q + .1) and torch.equal(pressed.finger_q, q)
