"""Hand engagement: which hand works on the object, from reference finger-object distances."""
import sys
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import test_v1d_mdp as fx
from dexgym.tasks.direct.bimanual_hoi_s0 import finger_contact as fc
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import reset_history, reward
from dexgym.tasks.direct.bimanual_hoi_s0.hand_engagement import (EngagementConfig, carried_by_someone,
                                                                     engagement_from_distance, hand_shares)

CFG = EngagementConfig()


def test_short_regrasps_stay_engaged_and_a_departure_frees_only_that_hand():
    near = np.full((200, 2), .008)
    near[50:60, 0] = .040   # 10-step regrasp
    near[100:, 0] = .080    # the left hand leaves for good
    w = engagement_from_distance(near)
    assert (w[:100] == 1).all() and (w[:, 1] == 1).all()
    assert w[120:, 0].max() == 0 and (np.diff(w[99:120, 0]) <= 0).all()


def test_transfer_hands_the_object_over_without_a_gap():
    near = np.full((300, 2), .008)
    near[:120, 1], near[160:, 0] = .1, .1  # left holds, both hold, right holds
    w = engagement_from_distance(near)
    assert w[:, 0].argmin() > 160 and w[0, 1] == 0 and w[120, 1] == 1
    assert (w.max(1) == 1).all()


def test_hovering_close_to_the_object_is_not_free():
    near = np.full((100, 2), .008); near[30:70, 0] = .018
    assert (engagement_from_distance(near) == 1).all()


def test_an_object_on_an_open_palm_still_has_a_carrier():
    near = np.full((100, 2), .15); near[:, 0] = .008
    near[40:70, 0] = .027   # it rolls onto the palm, away from the fingers
    free = engagement_from_distance(near)
    assert free[55].max() == 0
    w = carried_by_someone(free, near, np.ones(100, bool))
    assert (w[:, 0] == 1).all() and (w[:, 1] == 0).all()
    assert np.array_equal(carried_by_someone(free, near, np.zeros(100, bool)), free)  # on the table nobody has to


def test_equal_shares_when_both_hands_work():
    assert torch.equal(hand_shares(torch.ones(3, 2), .3), torch.full((3, 2), .5))
    s = hand_shares(torch.tensor([[1., 0.]]), .3)
    assert torch.allclose(s, torch.tensor([[1 / 1.3, .3 / 1.3]]))


def test_free_hand_is_rewarded_for_staying_off_the_object(monkeypatch):
    count = torch.tensor([[3., 0.], [3., 3.]])
    monkeypatch.setattr(fc, "soft_finger_count", lambda *a: count)
    b = object.__new__(fc.FingerContactBonus)
    b.geometry, b.config, b.boost, b.engagement = None, fc.FingerContactConfig(weight=.1), None, None
    b.target = torch.tensor([[2., .5]])
    state, cursor = SimpleNamespace(hand_points=None, object_pose=None), torch.zeros(2, dtype=torch.long)
    old = b(state, cursor)[1]
    assert old[1] > old[0]  # the previous bonus pays the free hand for touching
    b.engagement = SimpleNamespace(at=lambda c: torch.tensor([[1., 0.]]).expand(len(c), 2))
    new = b(state, cursor)[1]
    assert new[0] > new[1] and torch.isclose(new[0], torch.tensor(.1))


def test_reward_is_unchanged_with_both_hands_engaged_and_ignores_the_object_for_a_free_hand():
    state, goal, contacts = fx._fixture(2)[:3]
    decoded, history = fx._decode(state, goal), reset_history(state)
    base = reward(state, goal, contacts, decoded, history).hand_tracking
    both = torch.ones(2, 2, dtype=state.finger_q.dtype)
    assert torch.allclose(reward(state, goal, contacts, decoded, history, hand_engagement=(both, .3)).hand_tracking, base)
    # Move only the object: the free left hand loses nothing, the engaged right hand does.
    pose = state.object_pose.clone(); pose[:, 0] += .05
    moved = replace(state, object_pose=pose)
    score = lambda e: reward(moved, goal, contacts, decoded, history,
                             hand_engagement=(both * torch.tensor(e, dtype=both.dtype), .3)).hand_tracking
    assert (score([0., 1.]) < base).all() and torch.allclose(score([0., 0.]), base)
    assert (score([1., 1.]) < score([0., 0.])).all()


def test_object_credit_reaches_around_the_work_of_each_hand():
    from dexgym.tasks.direct.bimanual_hoi_s0.hand_engagement import object_credit

    engagement = torch.zeros(200, 2)
    engagement[60:100, 0] = 1.
    engagement[90:, 1] = 1.
    credit = object_credit(engagement, reach=25)
    assert credit.shape == engagement.shape
    assert credit[:35, 0].eq(0).all() and credit[35:125, 0].eq(1).all() and credit[125:, 0].eq(0).all()
    assert credit[:65, 1].eq(0).all() and credit[65:, 1].eq(1).all()


def test_leaving_hand_keeps_its_full_share_until_it_is_away():
    from dexgym.tasks.direct.bimanual_hoi_s0.hand_engagement import hand_shares, near_work_share

    engagement = torch.zeros(200, 2)
    engagement[:100, 0] = 1.
    engagement[50:, 1] = 1.
    share = near_work_share(engagement, .3, reach=25)
    assert torch.allclose(share[110], torch.ones(2)) and torch.allclose(share[150], torch.tensor([.3, 1.]))
    assert torch.allclose(hand_shares(engagement[110], share[110]), torch.tensor([.5, .5]))
    assert torch.allclose(hand_shares(engagement[150], share[150]), hand_shares(engagement[150], .3))
