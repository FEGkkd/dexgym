"""The relative-object observation drops only the absolute object columns and leaves the camera layout intact.

The layout is fixed at import from the environment, so each layout is built in its own interpreter.
"""

import json
import os
import subprocess
import sys

import torch

_PROBE = r"""
import json, sys, torch
from dexgym.tasks.direct.bimanual_hoi_s0 import mdp
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import (CAMERA_HISTORY, ActionHistory, Command, TrackingGoal,
                                                     TrackingState, observation)

def unit(x):
    return x / x.norm(dim=-1, keepdim=True)

def pose(g, *shape):
    return torch.cat((0.1 * torch.randn(*shape, 3, generator=g, dtype=torch.float64),
                      unit(torch.randn(*shape, 4, generator=g, dtype=torch.float64))), dim=-1)

def build(match):
    g = torch.Generator().manual_seed(7)
    n = 5
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    wrist, obj = pose(g, n, 2), pose(g, n)
    state = TrackingState(r(n, 40), r(n, 40), wrist, r(n, 2, 6), obj, r(n, 6), r(n, 2, 21, 3), r(n, 12),
                          pose(g, n, CAMERA_HISTORY))
    goal_wrist, goal_obj = (wrist.clone(), obj.clone()) if match else (pose(g, n, 2), pose(g, n))
    goal = TrackingGoal(r(n, 40), goal_wrist, goal_obj, r(n, 6), r(n, 2, 21, 3))
    history = ActionHistory(Command(r(n, 40), pose(g, n, 2)), r(n, 2, 6), r(n, 52), r(n, 52))
    return observation(state, goal, history, r(3))

print(json.dumps(dict(groups=mdp.OBSERVATION_GROUPS, obs=build(False).tolist(), matched=build(True).tolist())))
"""


def _layout(**env):
    run = subprocess.run([sys.executable, "-c", _PROBE], env=os.environ | env, capture_output=True, text=True,
                         check=True)
    data = json.loads(run.stdout.strip().splitlines()[-1])
    return data["groups"], torch.tensor(data["obs"], dtype=torch.float64), torch.tensor(data["matched"],
                                                                                         dtype=torch.float64)


def test_relative_object_layout_only_removes_absolute_object_columns():
    groups, camera, _ = _layout(DEXGYM_CAMERA_OBS="1", DEXGYM_RELATIVE_OBJECT_OBS="0")
    rel_groups, relative, matched = _layout(DEXGYM_CAMERA_OBS="1", DEXGYM_RELATIVE_OBJECT_OBS="1")
    assert sum(w for _, w in groups) == camera.shape[1] == 829
    assert sum(w for _, w in rel_groups) == relative.shape[1] == 805
    assert "object_state" not in dict(rel_groups)
    # Camera layout columns: object pose+twist 110:125, reference object pose 222:231, world object errors 442:454.
    removed = set(range(110, 125)) | set(range(222, 231))
    replaced = range(442, 454)
    kept = [i for i in range(829) if i not in removed]
    expected = camera[:, kept]
    new = [kept.index(i) for i in replaced]
    same = [j for j in range(len(kept)) if j not in new]
    torch.testing.assert_close(relative[:, same], expected[:, same], rtol=0., atol=0.)
    # The replacement is the object error in each wrist frame: goal-relative minus measured-relative position.
    rel_object, goal_rel_object = camera[:, 125:143].reshape(-1, 2, 9), camera[:, 363:381].reshape(-1, 2, 9)
    position_error = relative[:, new[:6]].reshape(-1, 2, 3)  # both positions, then both orientation errors
    torch.testing.assert_close(position_error, goal_rel_object[..., :3] - rel_object[..., :3])
    # It vanishes when object and wrists sit on the reference.
    match_error = matched[:, [kept.index(i) for i in replaced]]
    torch.testing.assert_close(match_error, torch.zeros_like(match_error), rtol=0., atol=1e-9)


def test_relative_object_layout_requires_camera_mode():
    run = subprocess.run([sys.executable, "-c", "import dexgym.tasks.direct.bimanual_hoi_s0.mdp"],
                         env=os.environ | dict(DEXGYM_CAMERA_OBS="0", DEXGYM_RELATIVE_OBJECT_OBS="1"),
                         capture_output=True, text=True)
    assert run.returncode != 0 and "requires DEXGYM_CAMERA_OBS=1" in run.stderr
