"""Sensing model: counter-based draws, latency, refresh hold, dropouts, delayed finger commands."""

from dataclasses import replace

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.mdp import CAMERA_HISTORY, CAMERA_OBS, TrackingState
from dexgym.tasks.direct.bimanual_hoi_s0.perception import (
    PERCEPTION_WIDTH, Perception, PerceptionConfig, abd_violation, hash_uniform, project_abd,
)

legacy_only = pytest.mark.skipif(CAMERA_OBS, reason="motion-capture sensing defaults")
camera_only = pytest.mark.skipif(not CAMERA_OBS, reason="needs DEXGYM_CAMERA_OBS=1")

QUIET = PerceptionConfig(
    object_position_sigma_m=0., object_position_bias_m=0., object_rotation_sigma_rad=0., object_rotation_bias_rad=0.,
    finger_sigma_rad=0., finger_bias_rad=0., finger_velocity_sigma=0., wrist_position_sigma_m=0.,
    wrist_rotation_sigma_rad=0., wrist_linear_velocity_sigma=0., wrist_angular_velocity_sigma=0.,
    wrist_bias_position_m=0., wrist_bias_rotation_rad=0., finger_latency_ms=None,
)


def make_state(n, offset=0.):
    g = torch.Generator().manual_seed(3)
    quat = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1)
    wrist_quat = torch.nn.functional.normalize(torch.randn(n, 2, 4, generator=g), dim=-1)
    obj = torch.cat((torch.full((n, 3), offset), quat), dim=-1)
    wrist = torch.cat((torch.randn(n, 2, 3, generator=g), wrist_quat), dim=-1)
    return TrackingState(torch.randn(n, 40, generator=g), torch.randn(n, 40, generator=g), wrist,
                         torch.randn(n, 2, 6, generator=g), obj, torch.randn(n, 6, generator=g),
                         torch.randn(n, 2, 21, 3, generator=g))


def test_hash_is_deterministic_and_uniform():
    seed = torch.arange(4096)
    step = torch.zeros(4096, dtype=torch.long)
    a = hash_uniform(seed, step, torch.arange(8))
    assert torch.equal(a, hash_uniform(seed, step, torch.arange(8)))
    assert 0 < float(a.min()) and float(a.max()) < 1
    assert abs(float(a.mean()) - .5) < .01
    assert not torch.equal(a, hash_uniform(seed, step + 1, torch.arange(8)))


def test_zero_scale_is_the_true_state():
    model = Perception()
    model.scale = 0.
    n = 64
    state = make_state(n)
    mask = torch.ones(n, dtype=torch.bool)
    running = model.reset(None, mask, torch.arange(n), state)
    assert running.shape == (n, PERCEPTION_WIDTH)
    for step in range(1, 6):
        following = make_state(n, offset=.01 * step)
        running = model.advance(running, following, torch.full((n,), step), following.finger_q)
        sensed = model.perceive(following, running, torch.full((n,), step))
        assert torch.equal(sensed.object_pose, following.object_pose)
        assert torch.equal(sensed.object_twist, following.object_twist)
        assert torch.equal(sensed.finger_q, following.finger_q)
        assert torch.allclose(sensed.wrist_pose, following.wrist_pose, atol=1e-6)
        assert torch.allclose(sensed.hand_points, following.hand_points, atol=1e-5)
        assert torch.equal(model.sent_finger(running, following.finger_q * 2), following.finger_q * 2)


def _episodes(model, n=4096):
    running = model.reset(None, torch.ones(n, dtype=torch.bool), torch.arange(n), make_state(n))
    return running, model.episode(running)


@legacy_only
def test_latency_and_refresh_hold():
    model = Perception(QUIET)
    model.scale = 1.
    n = 4096
    running, params = _episodes(model, n)
    assert set(params["latency"].tolist()) == {1, 2, 3}
    assert set(params["refresh"].tolist()) == {2., 3.}
    positions = []
    for step in range(1, 30):
        following = make_state(n, offset=float(step))
        positions.append(float(step))
        running = model.advance(running, following, torch.full((n,), step), following.finger_q)
        age, held = running[:, 2], running[:, 32]
        fresh = age == 0
        expected = torch.tensor(positions)[-1 - params["latency"].clamp_max(len(positions) - 1)]
        fresh &= params["latency"] < len(positions)
        assert torch.equal(held[fresh], expected[fresh])


@legacy_only
def test_dropouts_hold_the_last_measurement():
    model = Perception(replace(QUIET, dropout_probability=.2))
    model.scale = 1.
    n = 2048
    running, params = _episodes(model, n)
    seen = 0
    for step in range(1, 40):
        previous = running[:, 32].clone()
        following = make_state(n, offset=float(step))
        running = model.advance(running, following, torch.full((n,), step), following.finger_q)
        dropping = running[:, 3] > 0
        seen += int(dropping.sum())
        assert torch.equal(running[dropping, 32], previous[dropping])
    assert seen > 0


@legacy_only
def test_delayed_finger_commands():
    model = Perception(QUIET)
    model.scale = 1.
    n = 1024
    running, params = _episodes(model, n)
    first, second = torch.randn(n, 40), torch.randn(n, 40)
    following = make_state(n)
    running = model.advance(running, following, torch.ones(n, dtype=torch.long), first)
    sent = model.sent_finger(running, second)
    delayed = params["delayed"]
    assert 0 < int(delayed.sum()) < n
    assert torch.equal(sent[delayed], first[delayed])
    assert torch.equal(sent[~delayed], second[~delayed])


def test_memory_round_trip():
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.task_adapter import (
        GRADED_MEMORY_DIM, decode_memory, pack_memory,
    )

    n = 8
    encoded = torch.randn(n, GRADED_MEMORY_DIM + PERCEPTION_WIDTH)
    encoded[:, :4] = encoded[:, :4].abs().round()
    encoded[:, GRADED_MEMORY_DIM - 1] = 2.
    memory = decode_memory(encoded)
    assert torch.equal(memory["perception"], encoded[:, GRADED_MEMORY_DIM:])
    assert torch.equal(pack_memory(memory), encoded)


def test_replay_archive_keeps_perception_and_context(tmp_path):
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_replay import OnlineReplay
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.task_adapter import GRADED_MEMORY_DIM

    replay = OnlineReplay(8, 4, "cpu", graded_penetration=True, perception_width=PERCEPTION_WIDTH, domain=True)
    g = torch.Generator().manual_seed(1)
    for _ in range(6):
        row = {}
        for name, (width, dtype) in replay._fields.items():
            shape = (4, width) if width else (4,)
            row[name] = (torch.randn(shape, generator=g) if dtype == torch.float32
                         else torch.randint(0, 2, shape, generator=g).to(dtype))
        row["m"][:, GRADED_MEMORY_DIM:] = torch.randn(4, PERCEPTION_WIDTH, generator=g)
        replay.add(row)
    path = tmp_path / "replay.pt"
    replay.save(path, identity={"test": 1})
    restored = OnlineReplay.load(path, device="cpu", identity={"test": 1})
    for name in ("m", "sim", "x"):
        assert torch.equal(restored._storage[name][:6], replay._storage[name][:6])
    starts = restored.sample_starts(16) if restored._imagination_starts else None
    if starts is not None:
        assert starts["sim"].shape == (16, 10) and starts["m"].shape[-1] == GRADED_MEMORY_DIM + PERCEPTION_WIDTH


def test_arm_model_lags_and_caps_the_wrist():
    from math import pi

    model = Perception(QUIET)
    n = 512
    running, _ = _episodes(model, n)
    state = make_state(n)
    far = state.wrist_pose.clone()
    far[..., :3] += .5
    assert torch.equal(model.sent_wrist(running, state.wrist_pose, far), far)  # arm scale 0: exact
    model.arm_scale = 1.
    running = model.reset(None, torch.ones(n, dtype=torch.bool), torch.arange(n), state)
    sent = model.sent_wrist(running, state.wrist_pose, far)
    step = torch.linalg.vector_norm(sent[..., :3] - state.wrist_pose[..., :3], dim=-1)
    assert float(step.max()) <= .02 * .2 * 1.2 + 1e-6 and float(step.min()) > .02 * .2 * .8 - 1e-6
    near = state.wrist_pose.clone()
    near[..., :3] += 1e-4
    small = torch.linalg.vector_norm(model.sent_wrist(running, state.wrist_pose, near)[..., :3]
                                     - state.wrist_pose[..., :3], dim=-1)
    assert float(small.max()) < 3 ** .5 * 1e-4 * .02 / (.1 * .8) + 1e-7  # first-order lag


def test_abd_projection_reaches_only_what_the_hand_can():
    q = torch.zeros(3, 40)
    q[0, [5, 9, 13, 17]] = torch.tensor([.5, -.1, 0., 0.])     # beyond free range and closing on middle
    q[1, [29, 33]] = torch.tensor([.15, -.15])                   # right middle/ring closing by 0.3
    q[2, [5, 9, 13, 17]] = torch.tensor([.1, 0., -.1, -.2])      # spread apart: reachable
    limits = (.31, .2)
    projected = project_abd(q, limits)
    assert float(abd_violation(projected, limits).max()) < 1e-3
    assert torch.equal(projected[2], q[2])
    assert float(abd_violation(q, limits)[0]) > .3 and float(abd_violation(q, limits)[2]) == 0.
    assert torch.equal(projected[:, [0, 1, 2, 3, 6, 7]], q[:, [0, 1, 2, 3, 6, 7]])


@camera_only
def test_camera_history_shifts_on_refresh_and_fingers_lag():
    # Exercise the historical randomized lag independently of the selected response profile.
    model = Perception(replace(QUIET, dropout_probability=0., finger_lag_s=(.025, .06),
                               finger_deadband_rad=.02))
    model.scale = 1.
    model.arm_scale = 1.
    n = 512
    running, _ = _episodes(model, n)
    first = make_state(n)
    assert torch.allclose(model.perceive(first, running, torch.zeros(n, dtype=torch.long)).object_history[:, 0], model.perceive(first, running, torch.zeros(n, dtype=torch.long)).object_pose)
    for step in range(1, 30):
        following = make_state(n, offset=float(step))
        before = running.clone()
        command = following.finger_q + .1 * step
        sent = model.sent_finger(running, command)
        running = model.advance(running, following, torch.full((n,), step), command)
        history = model.perceive(following, running, torch.full((n,), step)).object_history
        assert history.shape == (n, CAMERA_HISTORY, 7)
        assert torch.equal(history[:, 0], model.perceive(following, running, torch.full((n,), step)).object_pose)
        refreshed = running[:, 2] == 0
        old = model.perceive(following, before, torch.full((n,), step - 1)).object_history
        assert torch.equal(history[refreshed, 1:], old[refreshed, :-1])
        assert torch.equal(history[~refreshed], old[~refreshed])
        # A 25-60 ms first-order lag trails a 0.1 rad/step ramp by at most 0.3 rad (3 steps).
        assert float((sent - command).abs().min()) > 0.
        assert float((sent - command).abs().max()) < .3 + 1e-4


@camera_only
def test_finger_velocity_is_the_difference_of_measured_angles():
    model = Perception(replace(QUIET, finger_sigma_rad=.01, finger_bias_rad=.02))
    n = 32
    first = make_state(n)
    running = model.reset(None, torch.ones(n, dtype=torch.bool), torch.arange(n), first)
    assert torch.equal(model.perceive(first, running, torch.zeros(n, dtype=torch.long)).finger_qd,
                       torch.zeros(n, 40))
    measured = model.perceive(first, running, torch.zeros(n, dtype=torch.long)).finger_q
    following = replace(first, finger_q=first.finger_q + .01)
    running = model.advance(running, following, torch.ones(n, dtype=torch.long), following.finger_q)
    sensed = model.perceive(following, running, torch.ones(n, dtype=torch.long))
    assert torch.allclose(sensed.finger_qd, (sensed.finger_q - measured) / .02, atol=1e-4)


@camera_only
def test_calibration_error_offsets_the_hand_not_the_command():
    model = Perception(replace(QUIET, wrist_latency_probability=0., wrist_bias_position_m=.004,
                               wrist_bias_rotation_rad=.026))
    n = 32
    state = make_state(n)
    running = model.reset(None, torch.ones(n, dtype=torch.bool), torch.arange(n), state)
    command = make_state(n, offset=.3).wrist_pose
    reached = model.sent_wrist(running, state.wrist_pose, command)  # arm scale 0: reached at once
    assert (reached[..., :3] - command[..., :3]).norm(dim=-1).max() > 1e-3
    sensed = model.perceive(replace(state, wrist_pose=reached), running, torch.ones(n, dtype=torch.long))
    assert torch.allclose(sensed.wrist_pose[..., :3], command[..., :3], atol=1e-5)
    assert torch.allclose((sensed.wrist_pose[..., 3:] * command[..., 3:]).sum(-1).abs(), torch.ones(n, 2), atol=1e-5)


@camera_only
def test_landmarks_come_from_measured_joints():
    model = Perception(replace(QUIET, finger_bias_rad=.05))
    model.landmarks = lambda q, wrist: q[:, :1, None, None].expand(len(q), 2, 21, 3) + wrist[:, :, None, :3]
    n = 8
    state = make_state(n)
    running = model.reset(None, torch.ones(n, dtype=torch.bool), torch.arange(n), state)
    sensed = model.perceive(state, running, torch.zeros(n, dtype=torch.long))
    assert torch.allclose(sensed.hand_points, model.landmarks(sensed.finger_q, sensed.wrist_pose))
    assert not torch.allclose(sensed.finger_q, state.finger_q)


@camera_only
def test_finger_samples_lag_within_one_publish_interval():
    model = Perception(replace(QUIET, finger_latency_ms=(1., 9.3)))
    n = 64
    first = make_state(n)
    running = model.reset(None, torch.ones(n, dtype=torch.bool), torch.arange(n), first)
    following = replace(first, finger_q=first.finger_q + .02)
    running = model.advance(running, following, torch.ones(n, dtype=torch.long), following.finger_q)
    sensed = model.perceive(following, running, torch.ones(n, dtype=torch.long))
    lag = (following.finger_q - sensed.finger_q)[:, 0] / .02 * 20  # ms
    assert float(lag.min()) >= 1. - 1e-3 and float(lag.max()) <= 9.3 + 1e-3 and float(lag.std()) > 1.


@camera_only
def test_camera_response_profile_step():
    from dexgym.tasks.direct.bimanual_hoi_s0.assets.build_assets import response_profile

    mode = response_profile()
    model = Perception(replace(QUIET, abd_limits=None))
    model.arm_scale = 1.
    n = 16
    first = make_state(n)
    running = model.reset(None, torch.ones(n, dtype=torch.bool), torch.arange(n), first)
    config = model.config
    assert config.finger_lag_s == {"legacy": (.025, .06), "nov12": (0., 0.), "r17": (.01, .01)}[mode]
    assert config.finger_deadband_rad == (0. if mode == "nov12" else .02)
    small = model.sent_finger(running, first.finger_q + .01) - first.finger_q
    large = model.sent_finger(running, first.finger_q + .12) - first.finger_q
    assert torch.allclose(small, torch.full_like(small, .01 if mode == "nov12" else 0.), atol=1e-6)
    if mode == "legacy":
        assert torch.all((large >= .03 - 1e-6) & (large <= .12 * .02 / .045 + 1e-6))
    else:
        expected = .08 if mode == "r17" else .12
        assert torch.allclose(large, torch.full_like(large, expected), atol=1e-6)
