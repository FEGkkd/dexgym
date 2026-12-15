"""teacher02: per-segment reference ends, random command sequences, and the privileged Teacher layout.

The layout tests need DEXGYM_TEACHER_OBS=1 (module-level switch, like DEXGYM_CAMERA_OBS); the rest run in either mode.
"""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.mdp import (
    OBSERVATION_DIM, OBSERVATION_DIM_WITHOUT_SURFACE, OBSERVATION_GROUPS, TEACHER_OBS, TaskProgress, TrackingGoal,
    advance, next_goal_index,
)

teacher_only = pytest.mark.skipif(not TEACHER_OBS, reason="needs DEXGYM_TEACHER_OBS=1")
STAGE1 = Path(__file__).resolve().parents[2] / "scripts/bimanual_hoi_s0/stage1_cc13"


def _clocked():
    sys.path.insert(0, str(STAGE1))
    import clocked

    return clocked


def test_segment_limits_end_each_episode_at_its_own_segment():
    # Two segments: frames 0..4 and 5..9. A tensor limit is the exclusive end of each cursor's segment.
    cursor = torch.tensor([3, 4, 8, 9])
    limit = torch.tensor([5, 5, 10, 10])
    progress = TaskProgress(cursor, torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long),
                            torch.zeros(4, dtype=torch.long))
    assert next_goal_index(progress, limit).tolist() == [4, 4, 9, 9]
    from dexgym.tasks.direct.bimanual_hoi_s0.mdp import TrackingState

    n = 4
    pose = torch.tensor([0., 0., 0., 0., 0., 0., 1.]).expand(n, 7)
    state = TrackingState(torch.zeros(n, 40), torch.zeros(n, 40), pose[:, None].expand(n, 2, 7),
                          torch.zeros(n, 2, 6), pose, torch.zeros(n, 6), torch.zeros(n, 2, 21, 3))
    goal = TrackingGoal(torch.zeros(n, 40), pose[:, None].expand(n, 2, 7), pose, torch.zeros(n, 6),
                        torch.zeros(n, 2, 21, 3))
    step = advance(progress, state, goal, None, 10_000, num_states=limit)
    assert step.reference_end.tolist() == [True, False, True, False]
    # A cursor already at its segment end does not move (the episode has ended there).
    assert step.progress.cursor.tolist() == [4, 4, 9, 9]


def test_random_command_sequences_cover_the_whole_clip_with_bounded_rates():
    clocked = _clocked()
    lo, hi = clocked.REVERSIBLE
    reversing = 0
    for seed in (*clocked.POOL_SEEDS[:12], *clocked.HELDOUT.values()):
        s, u = clocked.random_path(seed)
        assert s[0] == 0 and s[-1] == 805 and np.allclose(np.diff(s), u[:-1]) and u[-1] == 0
        assert np.all(np.abs(u) <= 1 + 1e-12)
        back = u[:-1] < 0
        reversing += bool(back.any())
        # Reversals stay inside the stable range the fixed profiles reverse in.
        assert np.all(s[:-1][back] <= hi + 1e-9) and np.all(s[1:][back] >= lo - 1e-9)
        # Every sequence holds (rate 0) at its start and at its end.
        assert u[0] == 0 and u[-2] == 0
    assert reversing >= 4
    assert not set(clocked.HELDOUT.values()) & set(clocked.POOL_SEEDS)
    a, b = clocked.random_path(clocked.POOL_SEEDS[0]), clocked.random_path(clocked.POOL_SEEDS[0])
    assert np.array_equal(a[0], b[0])


def test_incoming_rate_is_zero_at_segment_starts():
    clocked = _clocked()
    s = np.array([0., .5, 1., 1., 0., 1/3])
    assert np.allclose(clocked.incoming(s, (0, 4)), [0., .5, .5, 0., 0., 1/3])


@teacher_only
def test_teacher_layout_appends_rate_and_domain_and_keeps_surface():
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import V1G_INPUT_DIM, V1GActor, V1GCritic

    names = [name for name, _ in OBSERVATION_GROUPS]
    assert names[-2:] == ["command_rate", "privileged_domain"]
    assert V1G_INPUT_DIM == OBSERVATION_DIM == OBSERVATION_DIM_WITHOUT_SURFACE + 12
    obs = torch.randn(3, OBSERVATION_DIM)
    assert torch.equal(V1GCritic.simulation_input(obs), obs)
    assert torch.equal(V1GActor().simulation_input(obs), obs)


def _random_inputs(n=5):
    from dexgym.tasks.direct.bimanual_hoi_s0.mdp import ActionHistory, Command, TrackingState

    g = torch.Generator().manual_seed(0)
    unit = lambda *shape: torch.nn.functional.normalize(torch.randn(*shape, 4, generator=g), dim=-1)
    pose = lambda *shape: torch.cat((torch.randn(*shape, 3, generator=g), unit(*shape)), dim=-1)
    state = TrackingState(torch.randn(n, 40, generator=g), torch.randn(n, 40, generator=g), pose(n, 2),
                          torch.randn(n, 2, 6, generator=g), pose(n), torch.randn(n, 6, generator=g),
                          torch.randn(n, 2, 21, 3, generator=g), torch.randn(n, 12, generator=g))
    goal = TrackingGoal(torch.randn(n, 40, generator=g), pose(n, 2), pose(n), torch.randn(n, 6, generator=g),
                        torch.randn(n, 2, 21, 3, generator=g), torch.tensor([0., 1 / 3, .5, -.5, 1.]))
    history = ActionHistory(Command(torch.randn(n, 40, generator=g), pose(n, 2)), torch.randn(n, 2, 6, generator=g),
                            torch.randn(n, 52, generator=g), torch.randn(n, 52, generator=g))
    return state, goal, history


@teacher_only
def test_teacher_columns_are_rate_then_factors():
    from dexgym.tasks.direct.bimanual_hoi_s0.mdp import SURFACE_GEOMETRY_SLICE, observation

    state, goal, history = _random_inputs()
    gravity = torch.tensor([0., 0., -9.81])
    factors = torch.rand(5, 4) + .5
    obs = observation(state, goal, history, gravity, domain=factors)
    assert obs.shape == (5, OBSERVATION_DIM)
    assert torch.equal(obs[:, -5], goal.rate)
    assert torch.equal(obs[:, -4:], factors)
    assert torch.equal(obs[:, SURFACE_GEOMETRY_SLICE], state.surface_distance)
    nominal = observation(state, goal, history, gravity)
    assert torch.equal(nominal[:, -4:], torch.ones(5, 4)) and torch.equal(nominal[:, :-4], obs[:, :-4])


@teacher_only
def test_teacher_context_carries_factors_that_the_world_model_ignores(monkeypatch):
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.state_features import StateFeatures
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_dynamics import TeacherContextFeatures
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.task_adapter import SIM_CONTEXT_DIM, domain_columns

    sim = torch.randn(7, SIM_CONTEXT_DIM + 4)
    assert torch.equal(domain_columns(sim), sim[:, SIM_CONTEXT_DIM:])
    seen = {}
    monkeypatch.setattr(StateFeatures, "forward", lambda self, x, issued, previous, context: seen.setdefault("sim", context))
    features = TeacherContextFeatures.__new__(TeacherContextFeatures)
    torch.nn.Module.__init__(features)
    features(None, None, None, sim)
    assert torch.equal(seen["sim"], sim[:, :SIM_CONTEXT_DIM]) and TeacherContextFeatures.context_dim == 14


@teacher_only
def test_teacher_perception_keeps_true_object_state():
    from dexgym.tasks.direct.bimanual_hoi_s0.perception import Perception, PerceptionConfig

    assert PerceptionConfig().object_ground_truth
    state, _, _ = _random_inputs(6)
    model = Perception()
    model.scale = 1.
    mask = torch.ones(6, dtype=torch.bool)
    running = model.reset(None, mask, torch.arange(6), state)
    for step in range(1, 4):
        running = model.advance(running, state, torch.full((6,), step), state.finger_q)
        sensed = model.perceive(state, running, torch.full((6,), step))
        assert torch.equal(sensed.object_pose, state.object_pose)
        assert torch.equal(sensed.object_twist, state.object_twist)
        assert not torch.equal(sensed.finger_q, state.finger_q)
