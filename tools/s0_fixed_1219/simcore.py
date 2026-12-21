"""Native CPU simulation of the gt16 eval setting (cube1-gt gt_suite, arm model on, exact sensing,
hand-cube friction 0.22, 10-control start hold). One env = one world. Student never reads object state."""
import copy
import hashlib
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

G = Path('/home/ubuntu/dexgym/worktrees/cube1-gt')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(G / 'scripts/bimanual_hoi_s0/cube1_gt'))
import gt_suite as gs  # noqa: E402
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import START_HOLD, observation, next_goal_index, held  # noqa: E402
from dexgym.tasks.direct.bimanual_hoi_s0.env import CommandInfeasible  # noqa: E402
from dexgym.tasks.direct.bimanual_hoi_s0.ppo_evaluate import initialize_case, geometry_depth  # noqa: E402
from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization  # noqa: E402

TEACHER = G / 'artifacts/cube1_gt/runs/gt16/checkpoint_53000.actor.pt'
TEACHER_SHA = 'cad0a2c4f08903ca96338286c415de5839c72e3bdfb7e54fdf8cd03e182b9764'
# 667 non-object columns of the 817 interface (same split as s0_e2e_1218): drops object pose/twist,
# relative object, goal object pose/twist, goal-relative object, object errors and object pose history.
KEEP = np.r_[0:110, 143:210, 225:351, 369:430, 442:745]
assert len(KEEP) == 667
OBJECT_COLS = np.setdiff1d(np.arange(817), KEEP)
N_STEPS = 944
assert gs.GT_OBS and os.environ['GT_SUITE_FRICTION'] == '0.22' and START_HOLD == 10


def init():
    if not gs._STATE:
        assert hashlib.sha256(TEACHER.read_bytes()).hexdigest() == TEACHER_SHA
        gs._init(dict(library=os.environ['LIBRARY'], clip=os.environ['CLIP'], qualification=os.environ['Q'],
                      actor=str(TEACHER), migrate=False))
        gs._STATE['actor'].requires_grad_(False)
    return gs._STATE


def teacher():
    return init()['actor']


def scene():
    return init()['scene']


def make_env(seed=20261217):
    asset, model, ref, starts = scene()
    assert ref.control_intervals == 934
    env = gs._make_env(copy.deepcopy(model), ref, np.asarray(sorted(set(starts.tolist()) | {0}), dtype=np.int64),
                       'cpu', ref.control_intervals, reward_config=gs.REWARD_CONFIG, action_config=init()['action'])
    assert env.perception is not None
    env.perception.scale = 0.
    env.domain = DomainRandomization(fixed=[.22 / .7, 1., 1., 1.])
    env.rng.manual_seed(seed)
    return env


def starts():
    return np.asarray(sorted(set(scene()[3].tolist()) | {0}), dtype=np.int64)


def reset(env, frame=0, pose=None, rest=False):
    env.static_starts = 1. if rest else None
    obs = initialize_case(env, int(frame), pose)
    return obs


def perturbed_pose(frame, rng, pos_mm, rot_deg, tries=40):
    """Uniform-magnitude object offset relative to the reference grasp; rejected if it penetrates > 2 mm."""
    ref = scene()[2]
    nominal = ref.object_pose_ref[frame]
    for _ in range(tries):
        d, a = rng.normal(size=(2, 3))
        pose = nominal.copy()
        pose[:3] += d / np.linalg.norm(d) * rng.uniform(0, pos_mm) / 1000
        pose[3:] = (Rotation.from_rotvec(a / np.linalg.norm(a) * np.radians(rng.uniform(0, rot_deg)))
                    * Rotation.from_quat(nominal[3:])).as_quat()
        if geometry_depth(_probe(), frame, pose) <= .002:
            return pose
        pos_mm, rot_deg = pos_mm * .8, rot_deg * .8
    return None


_PROBE = None


def _probe():
    global _PROBE
    if _PROBE is None:
        _PROBE = make_env()
    return _PROBE


def kick(env, lin, ang):
    d = env.batch.physics.data[0]
    cols = np.asarray(env.batch.layout.object_qvel)
    d.qvel[cols[:3]] += np.asarray(lin)
    d.qvel[cols[3:]] += np.asarray(ang)
    env._state = env.batch.state()
    return env._observation()


def errors(step, env):
    """gt_suite convention: object pose after the step vs the (held) reference at the new cursor."""
    ref = env.reference
    c = int(step.transition.progress.cursor[0])
    p = step.state.object_pose[0].numpy()
    g = ref.object_pose_ref[c]
    return c, float(np.linalg.norm(p[:3] - g[:3]) * 1000), float(gs._rot_deg(p[None, 3:], g[None, 3:])[0])


def goal_pose(env):
    """Next-goal object pose the policy is asked to track this control (the target cloud pose)."""
    g = env._goal(next_goal_index(env.progress, env.limit(env.progress.cursor)), held(env.progress))
    return g.object_pose[0].numpy().astype(np.float32)


class HandGeoms:
    names = None

    def __init__(self, env):
        m = env.batch.physics.model
        ids = []
        for prefix in ('l_visual_', 'r_visual_'):
            sel = [i for i in range(m.ngeom) if m.geom(i).name.startswith(prefix)]
            assert len(sel) == 27
            ids += sel
        self.ids = np.array(ids)

    def __call__(self, env):
        d = env.batch.physics.data[0]
        return np.concatenate((d.geom_xpos[self.ids], d.geom_xmat[self.ids]), 1).astype(np.float32)  # (54, 12)


def obs_with_object(env, pose, twist, hist):
    state = replace(env._state, object_pose=pose, object_twist=twist, object_history=hist, surface_distance=None)
    goal = env._goal(next_goal_index(env.progress, env.limit(env.progress.cursor)), held(env.progress))
    return observation(state, goal, env.history, env.batch.gravity(), include_surface_geometry=False)


# Snapshots (whole python env state + MjData arrays), from s0_e2e_1218/core.py.
_ARR = ('qpos', 'qvel', 'ctrl', 'qacc_warmstart', 'act', 'qfrc_applied', 'xfrc_applied', 'mocap_pos', 'mocap_quat')
_PY = ('_state', 'progress', 'history', 'perception_state', 'rng', 'execution', 'command_queue')


def stash(e):
    ph = e.batch.physics
    return ([copy.deepcopy(getattr(e, k, None)) for k in _PY],
            {k: v.copy() for k, v in vars(ph).items() if isinstance(v, np.ndarray)},
            [getattr(ph.data[0], k).copy() for k in _ARR], ph.data[0].time)


def restore(e, stuff):
    import mujoco as mj
    state, p, arrays, t = stuff
    for k, v in zip(_PY, state):
        setattr(e, k, copy.deepcopy(v))
    for k, v in p.items():
        setattr(e.batch.physics, k, v.copy())
    data = e.batch.physics.data[0]
    for k, v in zip(_ARR, arrays):
        getattr(data, k)[:] = v
    data.time = t
    mj.mj_forward(e.batch.physics.model, data)
    data.qacc_warmstart[:] = arrays[3]
    return e
