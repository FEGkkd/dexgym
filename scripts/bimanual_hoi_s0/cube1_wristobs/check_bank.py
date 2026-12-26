"""Late start states (hard_bank.py) in the training physics with all gaps on, no training: check_bank.py BANK.npz POLICY_low.npz.  Through tmp/chk_y.sh on the training machine.
The states must arrive unchanged, not fly apart, and the policy must have something to learn from them: how often it is back within 12 deg after 2 s, against starts from the reference at frames 320 to 515."""
import os, sys
from pathlib import Path
import numpy as np, torch, warp as wp
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_physical_env
from dexgym.tasks.direct.bimanual_hoi_s0.perception import Perception
from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import MonitoredPenetrationConfig

asset, model, reference, starts = open_cube1_scene(Path(os.environ['LIBRARY']), os.environ['CLIP'], None, Path(os.environ['Q']))
n, dev = 256, 'cuda:0'; os.environ.pop('DEXGYM_RESET_BANK', None); env = make_physical_env(model, reference, starts, num_envs=n, device=dev, horizon=102, termination_config=MonitoredPenetrationConfig(rotation_rad=float(np.radians(45))))  # the training's ending rules
env.perception = Perception(); env.perception.scale = env.perception.arm_scale = 1.; env.domain = DomainRandomization()
z, b = np.load(sys.argv[1]), np.load(sys.argv[2]); t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=dev)
mean, std, W = t(b['norm_mean']), t(b['norm_std']), [(t(b[f'w{i}']), t(b[f'b{i}'])) for i in range(4)]
KEYS = ('frame', 'q', 'qd', 'wrist', 'wrist_twist', 'obj', 'obj_twist'); ok = lambda text, good: print('ok  ' if good else 'FAIL', text)


def policy(o):
    x = (o[:, :len(mean)]-mean)/std
    for i, (w, c) in enumerate(W):
        x = x@w.T+c
        if i < 3: x = torch.nn.functional.elu(x)
    return torch.tanh(x)


def fly(kind, controls=100):
    g = torch.Generator(dev).manual_seed(5)
    if kind is None: env.reset_bank_probability, focus = 0., env.starts[(env.starts >= 320) & (env.starts <= 515)]; frames = focus[torch.randint(len(focus), (n,), generator=g, device=dev)]
    else:
        sel = z['kind'] == kind; env.reset_bank = {k: torch.as_tensor(z[k][sel], device=dev) for k in KEYS}; env.reset_bank['frame'] = env.reset_bank['frame'].long(); total = int(sel.sum()); env.reset_bank_probability = 1.; frames = env.starts[torch.randint(len(env.starts), (n,), generator=g, device=dev)]
    env.reset(frames); s = env._state; left = len(env.reset_bank['frame']) if kind is not None else 0
    if kind is not None:
        d = (s.object_pose[:, None]-env.reset_bank['obj'][None]).abs().amax(-1).amin(1).max(); print(f'     {left} of {total} states start at a frame that training allows'); ok('states arrive unchanged (largest difference %.1e)' % d, d < 1e-5 and left > .9*total)
    alive, done_at, first, peak, jump, over, why = torch.ones(n, dtype=torch.bool, device=dev), torch.full((n,), controls, device=dev), None, 0, 0., 0, {}; deg = None; start_obj = s.object_pose.clone()
    for k in range(controls):
        e = env.step(policy(env._observation())); err = torch.rad2deg(e.error[1]); first = err if first is None else first; peak = max(peak, int(wp.to_torch(env.batch.data.nefc).max())); over += int(e.contacts.overflow.sum())
        if k == 2: jump = float((e.state.object_pose[:, :3]-start_obj[:, :3]).norm(dim=-1)[alive].max())*1000 if hasattr(e, 'state') else -1
        deg = torch.where(alive, err, deg if deg is not None else err); ended = alive & e.transition.failure; early = ended & (k < 10); [why.__setitem__(m, why.get(m, 0)+int((early & x).sum())) for m, x in (('finger stop or drop', e.dropped), ('no wrist command possible', e.action.command_infeasible), ('solver', e.transition.numerical_failure), ('rotation over 45 deg', ~e.dropped & (err > 45)), ('position', ~e.dropped & (err <= 45) & (e.error[0] > .05)), ('other', ~e.dropped & ~e.action.command_infeasible & (err <= 45) & (e.error[0] <= .05)))]; done_at = torch.where(ended, k+1, done_at); alive &= ~e.transition.done
    back = alive & (deg < 12); print('     %-28s starts %2.0f deg off (median, 90 %%: %2.0f) | after 2 s: still held %3.0f %%, within 12 deg %3.0f %%, lost within 0.2 s %3.0f %% | constraint rows at most %d, overflow %d, block moved at most %.0f mm in the first 3 controls' % (
        {None: 'reference, frames 320-515', 1: 'like the robot run', 2: 'simulated runs behind'}[kind], first.median(), first.quantile(.9), 100*alive.float().mean(), 100*back.float().mean(), 100*(done_at <= 10).float().mean(), peak, over, jump)); print('       ended within 0.2 s by', why); return back.float().mean().item(), (done_at <= 10).float().mean().item(), over


r = {k: fly(k) for k in (None, 1, 2)}
ok('no solver overflow', sum(x[2] for x in r.values()) == 0); ok('the late states hold together at first: lost within 0.2 s %.0f %% and %.0f %%' % (100*r[1][1], 100*r[2][1]), max(r[1][1], r[2][1]) < .1); ok('there is something to learn: back within 12 deg %.0f %% and %.0f %% against %.0f %% from the reference' % (100*r[1][0], 100*r[2][0], 100*r[None][0]), min(r[1][0], r[2][0]) < r[None][0])
