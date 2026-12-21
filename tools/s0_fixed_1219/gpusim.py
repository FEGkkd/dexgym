"""GPU (Warp sim_batch) worlds in the CPU harness's setting: same scene, Teacher contract, arm model (exact sensing),
hand-cube friction 0.22 x per-world domain factors, 10-control start hold. Per-world snapshot rows that any world can
take, converted from CPU stashes (simcore.stash) or taken on the GPU."""
import copy
import dataclasses

import numpy as np
import torch

import simcore as sc

DATA = ('qpos', 'qvel', 'ctrl', 'qacc_warmstart', 'act', 'xfrc_applied')
PYS = ('progress', 'history', 'perception_state')  # _state is recomputed from the physics after a restore
_CPU_PY = ('_state', 'progress', 'history', 'perception_state', 'rng', 'execution', 'command_queue')


def build(N, hold=0):
    import gt_suite as gs
    from dexgym.tasks.direct.bimanual_hoi_s0.env import EnvConfig, TrackingEnv
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_evaluate import CONTACTS_PER_WORLD, CONSTRAINTS_PER_WORLD
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import TERMINATION_CONFIG
    from dexgym.tasks.direct.bimanual_hoi_s0.perception import Perception
    asset, model, ref, starts = sc.scene()
    if hold:
        ref = gs.held_reference(ref, hold)
        starts = np.asarray([0])
    starts = np.asarray(sorted(set(np.asarray(starts).tolist()) | {0}), dtype=np.int64)
    env = TrackingEnv(EnvConfig(num_envs=N, device='cuda:0', gravity=1., horizon=ref.control_intervals,
                                contacts_per_world=CONTACTS_PER_WORLD, constraints_per_world=CONSTRAINTS_PER_WORLD,
                                action=sc.init()['action'], reward=gs.REWARD_CONFIG, termination=TERMINATION_CONFIG),
                      reference=ref, model=copy.deepcopy(model), qualified_frames=starts)
    # The CPU harness never acts on the timeout flag (it runs controls + START_HOLD; the start hold's controls also
    # count as steps). Here a timeout would auto-reset the world 10 controls early: disable it.
    from dataclasses import replace as _replace
    env.config = _replace(env.config, horizon=10 ** 6)
    env.perception = Perception()
    env.perception.scale = 0.
    env.perception.arm_scale = 1.
    env.domain = None
    env.reset(frames=0)  # creates the per-world progress/history/perception structures that restores write into
    return env


def hand_geom_ids(env):
    m = env.model
    ids = []
    for prefix in ('l_visual_', 'r_visual_'):
        sel = [i for i in range(m.ngeom) if m.geom(i).name.startswith(prefix)]
        assert len(sel) == 27
        ids += sel
    return torch.as_tensor(ids, device=env.device)


def geoms(env, ids):
    """(N, 54, 12) world xpos + xmat of the 54 visual hand geoms (same as simcore.HandGeoms)."""
    import warp as wp
    d = env.batch.data
    return torch.cat((wp.to_torch(d.geom_xpos)[:, ids], wp.to_torch(d.geom_xmat)[:, ids].flatten(-2)), -1)


def leaves(x, out=None):
    out = [] if out is None else out
    if isinstance(x, torch.Tensor):
        out.append(x)
    elif dataclasses.is_dataclass(x):
        for f in dataclasses.fields(x):
            leaves(getattr(x, f.name), out)
    elif isinstance(x, dict):
        for v in x.values():
            leaves(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            leaves(v, out)
    return out


def take(env, idx):
    """Snapshot rows of worlds idx as GPU tensors {name: (len(idx), ...)}."""
    import warp as wp
    d = env.batch.data
    out = {k: wp.to_torch(getattr(d, k))[idx].clone() for k in DATA}
    out['_previous_wrist'] = env.batch._previous_wrist[idx].clone()
    N = env.num_envs
    for k in PYS:
        for i, leaf in enumerate(leaves(getattr(env, k))):
            if leaf.ndim and leaf.shape[0] == N:
                out[f'{k}.{i}'] = leaf[idx].clone()
    return out


def row(snap, i):
    """One world's row (numpy) out of a take() result."""
    return {k: v[i].cpu().numpy() for k, v in snap.items()}


def from_cpu(stash):
    """CPU stash (simcore.stash, one native world) -> snapshot row."""
    state, phys, arrays, _ = stash
    arr = dict(zip(sc._ARR, arrays))
    out = {k: np.asarray(arr[k]) for k in DATA}
    out['_previous_wrist'] = np.asarray(phys['_previous_wrist_target'][0])
    py = dict(zip(_CPU_PY, state))
    assert py['execution'] is None and py['command_queue'] is None
    for k in PYS:
        for i, leaf in enumerate(leaves(py[k])):
            if leaf.ndim and leaf.shape[0] == 1:
                out[f'{k}.{i}'] = leaf[0].numpy()
    return out


def restore(env, idx, rows, domain=None):
    """Write snapshot rows into worlds idx (list), optionally with their domain factors (N,4 tensor updated in
    place and pushed). Returns nothing; call env._observation() afterwards."""
    import warp as wp
    dev = env.device
    N = env.num_envs
    it = torch.as_tensor(idx, device=dev)
    st = lambda k: torch.as_tensor(np.stack([r[k] for r in rows]), device=dev)
    d = env.batch.data
    with env.batch.stream():
        if domain is not None:
            env.batch.set_domain(domain)
        for k in DATA:
            t = wp.to_torch(getattr(d, k))
            t[it] = st(k).to(t.dtype)
        env.batch._previous_wrist[it] = st('_previous_wrist').float()
        for k in PYS:
            for i, leaf in enumerate(leaves(getattr(env, k))):
                if leaf.ndim and leaf.shape[0] == N:
                    key = f'{k}.{i}'
                    if all(key in r for r in rows):
                        leaf[it] = st(key).to(leaf.dtype)
                    elif k == 'progress' and i == 4:
                        # a fresh CPU reset (initialize_case) has the 4-field TaskProgress; the graded penetration
                        # counter it lacks starts at zero (mdp.advance: zeros_like(steps))
                        leaf[it] = torch.as_tensor(np.stack([r[key] if key in r else np.zeros((), np.int64)
                                                             for r in rows]), device=dev).to(leaf.dtype)
                    else:
                        raise KeyError(key)
        env.batch.mjw.kinematics(env.batch._model, env.batch.data)
        env._state = env.batch.state()


def errors(env, state, cursor, ref):
    """gt_suite convention (object pose after the step vs the reference at the new cursor): mm, deg."""
    g = ref[cursor]
    p = state.object_pose
    pe = 1000 * (p[:, :3] - g[:, :3]).norm(dim=-1)
    dq = (p[:, 3:] * g[:, 3:]).sum(-1).abs().clamp(max=1.)
    return pe, torch.rad2deg(2 * torch.arccos(dq))


def goal_pose(env):
    from dexgym.tasks.direct.bimanual_hoi_s0.mdp import next_goal_index, held
    return env._goal(next_goal_index(env.progress, env.limit(env.progress.cursor)), held(env.progress)).object_pose
