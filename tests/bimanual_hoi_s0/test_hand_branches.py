"""One actor branch per hand: column ownership, isolation of the hands, action layout. Run with DEXGYM_HAND_BRANCHES=1,
once alone and once with DEXGYM_WRIST_OBS=1 DEXGYM_CAMERA_OBS=1 (the wrist-frame observation)."""
import os

import pytest
import torch

if os.environ.get("DEXGYM_HAND_BRANCHES") != "1":
    pytest.skip("set DEXGYM_HAND_BRANCHES=1", allow_module_level=True)

from dexgym.tasks.direct.bimanual_hoi_s0 import mdp
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import hand_branches as hb
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import V1G_INPUT_DIM, V1GActor


def _pose(n, *shape):
    q = torch.randn(n, *shape, 4)
    return torch.cat((torch.randn(n, *shape, 3), q / q.norm(dim=-1, keepdim=True)), -1)


def _inputs(n=3):
    ahead = mdp.WRIST_FUTURE_FRAMES
    preview = (torch.randn(n, ahead, 40), _pose(n, ahead, 2), _pose(n, ahead)) if mdp.WRIST_OBS else None
    state = mdp.TrackingState(finger_q=torch.randn(n, 40), finger_qd=torch.randn(n, 40), wrist_pose=_pose(n, 2),
                              wrist_twist=torch.randn(n, 2, 6), object_pose=_pose(n), object_twist=torch.randn(n, 6),
                              hand_points=torch.randn(n, 2, 21, 3))
    goal = mdp.TrackingGoal(torch.randn(n, 40), _pose(n, 2), _pose(n), torch.randn(n, 6), torch.randn(n, 2, 21, 3),
                            hand_role=torch.rand(n, 3, 2), preview=preview)
    history = mdp.ActionHistory(mdp.Command(torch.randn(n, 40), _pose(n, 2)), torch.randn(n, 2, 6),
                                torch.randn(n, 52), torch.randn(n, 52),
                                torch.randn(n, mdp.WRIST_OLDER_ACTIONS * 52) if mdp.WRIST_OBS else None)
    return state, goal, history


def _observe(state, goal, history):
    return mdp.observation(state, goal, history, torch.tensor([0., 0., -9.8]), include_surface_geometry=False)


@pytest.mark.skipif(not mdp.WRIST_OBS, reason="the wrist-frame observation")
def test_every_wrist_frame_column_has_the_right_owner():
    from dataclasses import replace

    torch.manual_seed(0)
    state, goal, history = _inputs()
    owners = hb.observation_owners(include_surface=False)
    base = _observe(state, goal, history)
    assert base.shape[-1] == len(owners) == V1G_INPUT_DIM == 1205
    fingers, wrists, cube = goal.preview

    def changed(s=state, g=goal, h=history):
        return (_observe(s, g, h) != base).any(0)

    for hand in (0, 1):
        def moved(x, *shape):
            x = x.clone()
            view = x.reshape(shape)
            view[..., hand, :] = _pose(*view.shape[:-2]) if view.shape[-1] == 7 else torch.randn_like(view[..., hand, :])
            return x
        n, ahead = fingers.shape[:2]
        actions = [x.clone() for x in (history.previous_action, history.previous_previous_action, history.older_actions)]
        for x in actions:
            x[:, (hb.ACTION_OWNERS == hand).repeat(x.shape[-1] // 52)] += 1
        s = replace(state, finger_q=moved(state.finger_q, n, 2, 20), finger_qd=moved(state.finger_qd, n, 2, 20),
                    wrist_pose=moved(state.wrist_pose, n, 2, 7), wrist_twist=moved(state.wrist_twist, n, 2, 6))
        g = replace(goal, preview=(moved(fingers, n, ahead, 2, 20), moved(wrists, n, ahead, 2, 7), cube))
        h = replace(history, previous_action=actions[0], previous_previous_action=actions[1], older_actions=actions[2])
        different = changed(s, g, h)
        assert set(owners[different].tolist()) == {hand, hb.CROSS}
        assert different[owners == hand].all() and different[owners == hb.CROSS].all()
    both = changed(replace(state, object_pose=_pose(len(cube))), replace(goal, preview=(fingers, wrists, _pose(*cube.shape[:2]))))
    assert owners[both].bincount().tolist() == [9 * (mdp.WRIST_FUTURE_FRAMES + mdp.CAMERA_HISTORY)] * 2  # the cube, seen from each hand
    role = goal.hand_role.clone()
    role[..., 1] = 2.
    assert changed(g=replace(goal, hand_role=role)).nonzero().flatten().tolist() == [1200, 1202, 1204]  # (horizon, hand)


@pytest.mark.skipif(mdp.WRIST_OBS, reason="the original layout")
def test_every_column_has_the_right_owner():
    from dataclasses import replace

    torch.manual_seed(0)
    state, goal, history = _inputs()
    owners = hb.observation_owners(include_surface=False)
    base = _observe(state, goal, history)
    assert base.shape[-1] == len(owners) == V1G_INPUT_DIM
    for hand in (0, 1):
        def moved(x, per_hand):  # new values for one hand only
            x = x.clone()
            view = x.reshape(len(x), 2, -1) if per_hand else x
            view[:, hand] = _pose(len(x)) if view.shape[-1] == 7 else torch.randn_like(view[:, hand])
            return view.reshape(x.shape)
        s = replace(state, finger_q=moved(state.finger_q, True), finger_qd=moved(state.finger_qd, True),
                    wrist_pose=moved(state.wrist_pose, False), wrist_twist=moved(state.wrist_twist, False),
                    hand_points=moved(state.hand_points, False))
        g = replace(goal, finger_q=moved(goal.finger_q, True), wrist_pose=moved(goal.wrist_pose, False),
                    hand_points=moved(goal.hand_points, False))
        action = history.previous_action.clone()
        action[:, hb.ACTION_OWNERS == hand] += 1
        h = replace(history, previous_command=mdp.Command(moved(history.previous_command.finger_q, True),
                                                          moved(history.previous_command.wrist_pose, False)),
                    previous_wrist_twist=moved(history.previous_wrist_twist, False), previous_action=action)
        changed = (_observe(s, g, h) != base).any(0)
        assert set(owners[changed].tolist()) == {hand, hb.CROSS}
        assert changed[owners == hand].all()
    changed = (_observe(replace(state, object_twist=state.object_twist + 1), goal, history) != base).any(0)
    assert set(owners[changed].tolist()) == {hb.OBJECT}


def test_a_hand_changes_only_through_the_message_and_its_weights_stay_separate():
    torch.manual_seed(1)
    actor = V1GActor()
    x = torch.randn(4, V1G_INPUT_DIM)
    actor(x)[:, hb.ACTION_OWNERS == 0].sum().backward()
    for name, parameter in actor.named_parameters():
        used = parameter.grad.flatten(1).abs().sum(1) > 0
        assert used.tolist() == ([True, True] if ".encode." in name else [False, True] if ".message." in name else [True, False]), name
    with torch.no_grad():
        actor.net[0].message.weight.zero_()
        actor.net[0].message.bias.zero_()
        owners = hb.observation_owners(include_surface=False)
        y = x.clone()
        y[:, owners == 1] += 1
        before, after = actor(x), actor(y)
        assert torch.equal(before[:, hb.ACTION_OWNERS == 0], after[:, hb.ACTION_OWNERS == 0])
        assert not torch.equal(before[:, hb.ACTION_OWNERS == 1], after[:, hb.ACTION_OWNERS == 1])


def test_checkpoint_round_trip():
    actor = V1GActor()
    again = V1GActor.from_state_dict(actor.state_dict())
    x = torch.randn(2, V1G_INPUT_DIM)
    assert torch.equal(actor(x), again(x)) and sum(p.numel() for p in actor.parameters()) < 4e6
