"""DEXGYM_WRIST_TURN_COST: a training cost on wrist commands that change direction faster than the arms can."""
from math import pi

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0 import mdp
from test_v1d_mdp import _fixture


def test_size():
    still = torch.zeros(3, 2, 6, dtype=torch.float64)
    turn = still.clone()
    turn[1, 0, 3] = 800 * pi / 180 * .02          # one hand at the arm's limit
    turn[2, :, 5] = 100 * 800 * pi / 180 * .02    # both far above it: bounded by 4
    turn[0, :, :3] = 9.                           # moving without turning costs nothing
    cost = mdp.wrist_turn_cost(turn, still)
    assert cost[0] == 0 and cost[1] == pytest.approx(.4) and 3.9 < cost[2] < 4
    assert torch.equal(mdp.wrist_turn_cost(turn, turn), cost * 0)   # a steady turn costs nothing


def test_off_by_default_and_subtracted_when_on(monkeypatch):
    from test_v1d_mdp import reward

    fixture = _fixture(2)
    state = next(x for x in fixture if isinstance(x, mdp.TrackingState))
    goal = next(x for x in fixture if isinstance(x, mdp.TrackingGoal))
    history = mdp.reset_history(state)
    raw = torch.zeros(2, mdp.ACTION_DIM, dtype=torch.float64); raw[1, 46] = .5
    limit = torch.full((40,), 3., dtype=torch.float64)
    decoded = mdp.decode_action(raw, goal, history, -limit, limit)
    contacts = next((x for x in fixture if isinstance(x, mdp.ContactSummary)), None)
    assert mdp.WRIST_TURN_COST == 0
    off = reward(state, goal, contacts, decoded, history)
    monkeypatch.setattr(mdp, "WRIST_TURN_COST", .1)
    on = reward(state, goal, contacts, decoded, history)
    assert "wrist_turn" not in off.regularizers and "wrist_turn" in on.regularizers
    expected = .1 * mdp.wrist_turn_cost(decoded.issued_wrist_twist, history.previous_wrist_twist)
    assert torch.allclose(off.total - on.total, expected) and expected[1] > expected[0]
