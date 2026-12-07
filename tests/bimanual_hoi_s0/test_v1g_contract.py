"""CPU regressions for physical controls, graded contact and replay."""

import json
from dataclasses import asdict, replace
from math import radians

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.mdp import (
    ActionScales, ContactSummary, TrackingGoal, TrackingState, action_scales_from_dict, advance,
    commit_history, contact_termination_mask, decode_action, orientation_error, reset_history,
    reset_progress, reward, reward_config_from_dict, termination_from_dict,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import (
    ACTION_SCALES, EXPLORATION_ACTION_NOISE, HISTORICAL_ACTION_SCALES, HISTORICAL_REWARD_CONFIG,
    HISTORICAL_TERMINATION_CONFIG, REWARD_CONFIG, TERMINATION_CONFIG,
    action_scales_for_saved_contract, exploration_std,
)


def _fixture(worlds=1):
    q = torch.zeros(worlds, 40, dtype=torch.float64)
    wrist = q.new_zeros((worlds, 2, 7))
    wrist[..., 0] = q.new_tensor((-.1, .1))
    wrist[..., 6] = 1.
    obj = q.new_zeros((worlds, 7))
    obj[:, 2] = .5
    obj[:, 6] = 1.
    points = wrist[..., :3].unsqueeze(-2).expand(worlds, 2, 21, 3).clone()
    contacts = ContactSummary(q.new_zeros((worlds, 2, 6)), q.new_zeros((worlds, 2, 6)),
                              q.new_zeros((worlds,)), q.new_zeros((worlds,)), q.new_zeros((worlds,)),
                              torch.zeros(worlds, dtype=torch.bool), torch.zeros(worlds, dtype=torch.bool))
    state = TrackingState(q, q.clone(), wrist, q.new_zeros((worlds, 2, 6)), obj, q.new_zeros((worlds, 6)), points)
    goal = TrackingGoal(q, wrist, obj, state.object_twist, points)
    return state, goal, contacts


def _decode(raw, goal, history, scales):
    return decode_action(raw, goal, history, raw.new_full((40,), -2.), raw.new_full((40,), 2.), scales)


def _reward(state, goal, contacts, decoded, history, *, depth=None, config=REWARD_CONFIG):
    return reward(state, goal, contacts, decoded, history, config,
                  termination_config=TERMINATION_CONFIG, modeled_object_penetration=depth)


@pytest.mark.parametrize(("scales", "translation_m", "rotation_rad"), [
    (ACTION_SCALES, .025, radians(15.)),
    (HISTORICAL_ACTION_SCALES, .06, 1.),
])
def test_request_has_per_wrist_radial_bounds_and_retains_servo_limits(scales, translation_m, rotation_rad):
    state, goal, _ = _fixture()
    history = reset_history(state)
    action = state.finger_q.new_full((1, 52), 1.5)
    action[0, 20:40] *= -1
    decoded = _decode(action, goal, history, scales)
    torch.testing.assert_close(decoded.requested.finger_q[:, :20], action.new_full((1, 20), .25))
    torch.testing.assert_close(decoded.requested.finger_q[:, 20:40], action.new_full((1, 20), -.25))
    dp = decoded.requested.wrist_pose[..., :3] - goal.wrist_pose[..., :3]
    dr = orientation_error(goal.wrist_pose[..., 3:], decoded.requested.wrist_pose[..., 3:])
    torch.testing.assert_close(dp.norm(dim=-1), action.new_full((1, 2), translation_m))
    torch.testing.assert_close(dr.norm(dim=-1), action.new_full((1, 2), rotation_rad))
    assert (scales.linear_speed, scales.angular_speed, scales.linear_acceleration, scales.angular_acceleration) == (
        .75, 8., 40., 260.,
    )
    assert scales.reference_fallback and scales.first_frame_wrist_ramp == 0
    assert not decoded.command_infeasible.any()
    lv, av = decoded.issued_wrist_twist.split(3, dim=-1)
    assert lv.norm(dim=-1).amax() <= min(scales.linear_speed, .02 * scales.linear_acceleration) + 1e-8
    assert av.norm(dim=-1).amax() <= min(scales.angular_speed, .02 * scales.angular_acceleration) + 1e-8
    for _ in range(10):
        history = commit_history(history, decoded)
        decoded = _decode(-decoded.raw_action, goal, history, scales)
        assert not decoded.command_infeasible.any()
        issued = decoded.issued.wrist_pose
        assert (issued[..., :3] - goal.wrist_pose[..., :3]).norm(dim=-1).amax() <= scales.translation_m + 1e-8
        angle = orientation_error(goal.wrist_pose[..., 3:], issued[..., 3:]).norm(dim=-1)
        assert angle.amax() <= scales.rotation_rad + 1e-8
        lv, av = decoded.issued_wrist_twist.split(3, dim=-1)
        dl, da = (decoded.issued_wrist_twist - history.previous_wrist_twist).split(3, dim=-1)
        assert lv.norm(dim=-1).amax() <= scales.linear_speed + 1e-8
        assert av.norm(dim=-1).amax() <= scales.angular_speed + 1e-8
        assert dl.norm(dim=-1).amax() <= .02 * scales.linear_acceleration + 1e-8
        assert da.norm(dim=-1).amax() <= .02 * scales.angular_acceleration + 1e-8


def test_saved_action_contract_preserves_each_physical_exploration_scale():
    for scales in (ACTION_SCALES, HISTORICAL_ACTION_SCALES):
        assert action_scales_for_saved_contract(asdict(scales)) is scales
        std = exploration_std(torch.zeros(52, dtype=torch.float64), scales=scales)
        torch.testing.assert_close(std[40:46] * scales.translation_m, std.new_full((6,), .002))
        torch.testing.assert_close(std[46:] * scales.rotation_rad, std.new_full((6,), radians(1.)))
    with pytest.raises(ValueError, match="unregistered V1-G action"):
        action_scales_for_saved_contract(asdict(ACTION_SCALES) | {"translation_m": .03})


def test_equal_physical_residual_history_has_equal_regularizers():
    state, goal, contacts = _fixture()
    old = ActionScales()
    old_history, new_history = reset_history(state), reset_history(state)
    baseline = state.finger_q.new_zeros((1, 52))
    baseline[:, :40] = .16
    baseline[:, 40:46] = baseline.new_tensor((.42, -.23, .13, -.33, .12, .17))
    baseline[:, 46:] = baseline.new_tensor((-.37, .22, .12, .18, -.07, .27))
    ratios = baseline.new_tensor(
        [old.finger_rad / ACTION_SCALES.finger_rad] * 40
        + [old.translation_m / ACTION_SCALES.translation_m] * 6
        + [old.rotation_rad / ACTION_SCALES.rotation_rad] * 6
    )
    for multiplier in (.25, -.5, 1.):
        old_decoded = _decode(multiplier * baseline, goal, old_history, old)
        new_decoded = _decode(multiplier * baseline * ratios, goal, new_history, ACTION_SCALES)
        torch.testing.assert_close(old_decoded.requested.wrist_pose, new_decoded.requested.wrist_pose)
        torch.testing.assert_close(old_decoded.issued.wrist_pose, new_decoded.issued.wrist_pose)
        legacy = reward(state, goal, contacts, old_decoded, old_history)
        revised = _reward(state, goal, contacts, new_decoded, new_history)
        for name, value in legacy.regularizers.items():
            torch.testing.assert_close(revised.regularizers[name], value)
        unscaled = reward(state, goal, contacts, new_decoded, new_history)
        for name in ("action_rate", "action_acceleration", "wrist_residual"):
            assert unscaled.regularizers[name] < revised.regularizers[name]
        old_history = commit_history(old_history, old_decoded)
        new_history = commit_history(new_history, new_decoded)


def test_penetration_reward_curve_is_shared_and_differentiable():
    state, goal, contacts = _fixture(7)
    history = reset_history(state)
    decoded = _decode(history.previous_action, goal, history, ACTION_SCALES)
    depths = state.finger_q.new_tensor((.001, .002, .0025, .003, .004, .005, .006), requires_grad=True)
    physical = _reward(state, goal, replace(contacts, object_penetration=depths.detach()), decoded, history,
                       config=HISTORICAL_REWARD_CONFIG)
    modeled = _reward(state, goal, None, decoded, history, depth=depths, config=HISTORICAL_REWARD_CONFIG)
    torch.testing.assert_close(physical.total, modeled.total)
    torch.testing.assert_close(modeled.regularizers["hand_object_penetration"],
                               depths.new_tensor((0., 0., .015, .03, .09, .15, .15)))
    torch.testing.assert_close(modeled.object_tracking, torch.ones_like(depths))
    torch.testing.assert_close(modeled.hand_tracking, torch.ones_like(depths))
    modeled.total.sum().backward()
    torch.testing.assert_close(depths.grad[[0, 2, 4, 6]], depths.new_tensor((0., -30., -60., 0.)))


def test_default_reward_and_imagination_work_without_penetration():
    state, goal, contacts = _fixture(2)
    history = reset_history(state)
    decoded = _decode(history.previous_action, goal, history, ACTION_SCALES)
    measured = replace(contacts, object_penetration=state.finger_q.new_tensor([.002, .010]))
    physical = _reward(state, goal, measured, decoded, history)
    imagined = _reward(state, goal, None, decoded, history)
    historical = _reward(state, goal, measured, decoded, history, config=HISTORICAL_REWARD_CONFIG)
    torch.testing.assert_close(physical.total, imagined.total)
    torch.testing.assert_close(physical.total - historical.total, state.finger_q.new_tensor([0., .15]))
    assert "hand_object_penetration" not in imagined.regularizers
    progress = reset_progress(torch.tensor([10, 20]), graded_penetration=True)
    result = advance(progress, state, goal, None, 100, config=TERMINATION_CONFIG)
    assert not result.done.any()
    assert result.progress.cursor.tolist() == [11, 21]


def test_historical_hard_stop_and_consecutive_penetration_are_shared():
    state, goal, contacts = _fixture(4)
    starts = torch.tensor([10, 200, 400, 600])
    actual = imagined = reset_progress(starts, graded_penetration=True)
    for depth, counts, failures in (
        ((.0031, .004, .005, .0051), [1, 1, 1, 1], [False, False, False, True]),
        ((.004, .004, .003, .002), [2, 2, 0, 0], [False, False, False, False]),
        ((.0031, .002, .0031, .003), [3, 0, 1, 0], [True, False, False, False]),
    ):
        values = state.finger_q.new_tensor(depth)
        measured = replace(contacts, object_penetration=values)
        real = advance(actual, state, goal, measured, 100, config=HISTORICAL_TERMINATION_CONFIG)
        modeled = advance(imagined, state, goal, None, 100, config=HISTORICAL_TERMINATION_CONFIG,
                          modeled_object_penetration=values)
        assert real.failure.tolist() == modeled.failure.tolist() == failures
        assert real.progress.hand_object_penetration_steps.tolist() == counts
        torch.testing.assert_close(real.progress.hand_object_penetration_steps,
                                   modeled.progress.hand_object_penetration_steps)
        torch.testing.assert_close(contact_termination_mask(measured, HISTORICAL_TERMINATION_CONFIG, progress=real.progress),
                                   real.failure)
        # Reset every terminated lane just as the live collector does.
        actual = reset_progress(starts, real.progress, real.done)
        imagined = reset_progress(starts, modeled.progress, modeled.done)
        assert not actual.hand_object_penetration_steps[real.done].any()


def test_penetration_is_observed_without_ending_real_or_imagined_episode():
    state, goal, contacts = _fixture(4)
    starts = torch.tensor([10, 20, 30, 40])
    progress = reset_progress(starts, graded_penetration=True)
    depth = state.finger_q.new_tensor([.004, .006, .030, 0.])
    measured = replace(contacts, object_penetration=depth, self_penetration=depth.roll(1),
                       cross_penetration=depth.roll(2))
    for tick in range(1, 5):
        real = advance(progress, state, goal, measured, 100, config=TERMINATION_CONFIG)
        imagined = advance(progress, state, goal, None, 100, config=TERMINATION_CONFIG,
                           modeled_object_penetration=depth)
        assert not real.done.any() and not imagined.done.any()
        assert not contact_termination_mask(measured, TERMINATION_CONFIG, progress=real.progress).any()
        torch.testing.assert_close(real.progress.cursor, starts + tick)
        assert real.progress.hand_object_penetration_steps.tolist() == [tick, tick, tick, 0]
        progress = real.progress

    bad = replace(measured, overflow=torch.tensor([True, False, False, False]),
                  solver_failure=torch.tensor([False, True, False, False]))
    failed = advance(progress, state, goal, bad, 100, config=TERMINATION_CONFIG,
                     dropped=torch.tensor([False, False, True, False]),
                     command_infeasible=torch.tensor([False, False, False, True]))
    assert failed.failure.all()
    assert failed.numerical_failure.tolist() == [True, True, False, False]
    invalid = advance(progress, state, goal, None, 100, config=TERMINATION_CONFIG,
                      modeled_object_penetration=torch.full_like(depth, float("nan")))
    assert invalid.numerical_failure.all() and invalid.failure.all()
    timeout = advance(progress, state, goal, measured, 5, config=TERMINATION_CONFIG)
    assert timeout.truncated.all() and not timeout.failure.any()
    tail = reset_progress(torch.full_like(starts, 48), graded_penetration=True)
    end = advance(tail, state, goal, measured, 100, num_states=50, config=TERMINATION_CONFIG)
    assert end.reference_end.all() and not end.failure.any()


@pytest.mark.parametrize("error", ["position", "rotation"])
def test_gross_tracking_stops_on_tenth_tick(error):
    state, goal, contacts = _fixture()
    pose = state.object_pose.clone()
    if error == "position":
        pose[:, 0] += .101
    else:
        pose[:, 5] = 1.
        pose[:, 6] = 0.
    failed_state = replace(state, object_pose=pose)
    progress = reset_progress(torch.tensor([200]), graded_penetration=True)
    for tick in range(1, 11):
        step = advance(progress, failed_state, goal, contacts, 100, config=TERMINATION_CONFIG)
        assert step.failure.item() == (tick == 10)
        progress = step.progress
    drop = advance(progress, state, goal, contacts, 100, config=TERMINATION_CONFIG, dropped=torch.tensor([True]))
    assert drop.failure.item()


def test_contract_serializes_and_exploration_preserves_physical_amplitude():
    for config, deserialize in (
        (ACTION_SCALES, action_scales_from_dict),
        (REWARD_CONFIG, reward_config_from_dict),
        (TERMINATION_CONFIG, termination_from_dict),
    ):
        assert deserialize(json.loads(json.dumps(asdict(config)))) == config
    old = ActionScales()
    actual = exploration_std(torch.zeros(1, 52, dtype=torch.float64))
    converted = actual * actual.new_tensor(
        [ACTION_SCALES.finger_rad] * 40 + [ACTION_SCALES.translation_m] * 6 + [ACTION_SCALES.rotation_rad] * 6
    )
    expected = actual.new_tensor([old.finger_rad] * 40 + [old.translation_m] * 6 + [old.rotation_rad] * 6)
    torch.testing.assert_close(converted, EXPLORATION_ACTION_NOISE * expected)


def test_graded_memory_round_trips_through_lossless_online_replay(tmp_path):
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_replay import OnlineReplay
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.task_adapter import (
        GRADED_MEMORY_DIM, MEMORY_DIM, decode_memory, pack_memory, task_memory, unpack_progress,
    )

    state, _, _ = _fixture(2)
    starts = torch.tensor([200, 400])
    history = reset_history(state)
    old_memory = pack_memory(task_memory(reset_progress(starts), history))
    assert old_memory.shape[-1] == MEMORY_DIM
    graded = replace(reset_progress(starts, graded_penetration=True), hand_object_penetration_steps=torch.tensor([1, 2]))
    memory = pack_memory(task_memory(graded, history)).float()
    assert memory.shape[-1] == GRADED_MEMORY_DIM
    torch.testing.assert_close(memory[:, :MEMORY_DIM], old_memory.float())

    replay = OnlineReplay(3, 2, "cpu", graded_penetration=True)
    for tick in range(5):
        row = {name: torch.zeros_like(storage[0]) for name, storage in replay._storage.items()}
        row.update(m=memory.clone(), valid=torch.ones(2, dtype=torch.bool),
                   imagination_valid=torch.ones(2, dtype=torch.bool))
        row["m"][:, -1] = torch.tensor([tick % 3, (tick + 1) % 3])
        replay.add(row)
    path = tmp_path / "graded_replay.pt"
    identity = {"task": "V1-G"}
    replay.save(path, identity=identity)
    restored = OnlineReplay.load(path, device="cpu", identity=identity)
    assert restored.graded_penetration
    assert restored.counts() == replay.counts()
    initial = replay.sample_starts(20)["m"]
    final = restored.sample_starts(20)["m"]
    torch.testing.assert_close(initial, final)
    progress = unpack_progress(decode_memory(final))
    torch.testing.assert_close(progress.hand_object_penetration_steps, final[:, -1].long())
