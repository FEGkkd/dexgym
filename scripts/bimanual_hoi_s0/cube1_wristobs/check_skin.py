"""Checks of DEXGYM_SKIN_RANGE, DEXGYM_SPRING_SPREAD, DEXGYM_GLOVE_MM and the wider hand context of the world model, no training. Through remote.sh host.sh with the training's variables."""
import os, sys
from pathlib import Path
import numpy as np, torch, warp as wp
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_physical_env
from dexgym.tasks.direct.bimanual_hoi_s0.perception import Perception
from dexgym.tasks.direct.bimanual_hoi_s0 import domain as D, sim_batch
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import online_dynamics as O

ok = lambda text, good: print('ok  ' if good else 'FAIL', text)
_, model, reference, starts = open_cube1_scene(Path(os.environ['LIBRARY']), os.environ['CLIP'], None, Path(os.environ['Q']))
n = 256; env = make_physical_env(model, reference, starts, num_envs=n, device='cuda:0', horizon=30)
env.perception = Perception(); env.perception.scale = env.perception.arm_scale = 1.; env.domain = D.DomainRandomization(); env.domain.gap = 1.
s = torch.as_tensor(env.starts, device='cuda:0'); env.reset(s[torch.arange(n, device='cuda:0') * 2 % len(s)])
f = lambda name: wp.to_torch(getattr(env.batch._model, name)).cpu().numpy(); m, l, d = env.model, env.batch.layout, env.domain
geoms = np.asarray(sim_batch.finger_geoms(m)[0]); others = np.setdiff1d(np.arange(m.ngeom), geoms); x = f('geom_solimp')
(d0, w0), (d1, w1) = D.SKIN_RANGE[:2], D.SKIN_RANGE[2:]; h = d.skin_hardness.cpu().numpy()
ok('skin hardness %.2f to %.2f, impedance %.2f to %.2f, depth %.1f to %.1f mm, one value per hand pair' % (h.min(), h.max(), x[:, geoms, 0].min(), x[:, geoms, 0].max(), 1e3*x[:, geoms, 2].min(), 1e3*x[:, geoms, 2].max()),
   np.allclose(x[:, geoms, 0], (d0+(d1-d0)*h)[:, None], atol=1e-5) and np.allclose(x[:, geoms, 2], 1e-3*(w0+(w1-w0)*h)[:, None], atol=1e-7) and h.std() > .2)
ok('the other geoms and the other contact values are unchanged', np.allclose(x[:, others], m.geom_solimp[others][None]) and np.allclose(x[:, geoms][..., [1, 3, 4]], m.geom_solimp[geoms][None][..., [1, 3, 4]]))
size = 2e3*f('geom_size')[:, l.object_geom_id]; nominal = 2e3*m.geom_size[l.object_geom_id]; e = d.block_edges.cpu().numpy()
ok('block for the fingers: short edge %.1f to %.1f mm, long %.1f to %.1f (nominal %s)' % (size[:, 0].min(), size[:, 0].max(), size[:, 2].min(), size[:, 2].max(), nominal.round(1).tolist()), np.allclose(size-nominal, e[:, [0, 0, 1]], atol=1e-3))
dof = np.asarray(l.finger_qvel); j = m.dof_jntid[np.r_[dof[::4], dof[17::20]]]; a = m.jnt_qposadr[j]; k = f('jnt_stiffness')[:, j]/m.jnt_stiffness[j]; r = np.degrees(f('qpos_spring')[:, a]-m.qpos_spring[a]); F, G = D.SPRING_SPREAD
ok('glove springs of 12 joints: slope x %.2f to %.2f, rest angle %.1f to %.1f deg' % (k.min(), k.max(), r.min(), r.max()), k.min() > 1-F-1e-3 and k.max() < 1+F+1e-3 and abs(r).max() < G+1e-3 and k.std(0).min() > .1*F and r.std(0).min() > .3*G)
rest = np.setdiff1d(np.arange(m.njnt), j); ok('no other joint has a changed spring', np.allclose(np.broadcast_to(f('jnt_stiffness'), (n, m.njnt))[:, rest], m.jnt_stiffness[rest][None]))
c = d.context(env); ok('context has %d columns, the last two hardness and closer contact in mm: %.2f..%.2f, %.2f..%.2f' % (c.shape[1], *c[:, -2].aminmax(), *c[:, -1].aminmax()), c.shape[1] == 10+D.HAND_CONTEXT_DIM and torch.allclose(c[:, -2], d.skin_hardness) and torch.allclose(c[:, -1], .5*d.block_edges[:, 0]))
if D.WHOLE_HAND_STRENGTH:
    k = d.finger_stiffness.cpu().numpy(); lo, hi = d.config.finger_stiffness; same = np.ptp(k, axis=1) <= .25*(hi-lo)+1e-6; weak = (k <= .6).all(1)
    ok('fingers about equally strong in %.0f %% of the episodes, all ten at most 0.6 in %.0f %%, range %.2f to %.2f' % (100*same.mean(), 100*weak.mean(), k.min(), k.max()), abs(same.mean()-D.WHOLE_HAND_STRENGTH) < .12 and weak.mean() > .02 and k.min() >= lo-1e-6 and k.max() <= hi+1e-6)
p = torch.load(os.environ['CHECKPOINT'], map_location='cpu', weights_only=True)['engine']; wm = p['modules']['wm']; old = {k: v.clone() for k, v in wm.items()}
done = O.widen_for_hand_context(p['modules'], p['optimizers']); w = wm['net.0.weight']; known = old['input_mean'].numel()
ok('world model widened from %d to %d inputs, the first weights kept, the new ones 0' % (known, w.shape[1]), done and w.shape[1] == O.HandContextFeatures.feature_dim and torch.equal(w[:, :known], old['net.0.weight']) and not w[:, known:].any() and torch.equal(wm['input_std'][:known], old['input_std']))
net = O.OnlineDynamics(model, 'cuda:0'); net.load_state_dict(wm); print('     loaded into the wider world model, optimizer slots', {k: tuple(v.shape) for k, v in p['optimizers']['wm']['state'][p['optimizers']['wm']['param_groups'][0]['params'][0]].items() if hasattr(v, 'shape')})
g = torch.Generator('cuda:0').manual_seed(3); peak = 0
for _ in range(100):
    env.step(.3*torch.randn((n, 52), generator=g, device='cuda:0')); peak = max(peak, int(wp.to_torch(env.batch.data.nefc).max()))
over = int((wp.to_torch(env.batch.data.overflow) != 0).sum()) if hasattr(env.batch.data, 'overflow') else 0
ok('100 controls of %d worlds: finite, constraint rows at most %d of %d, overflow %d' % (n, peak, env.batch.constraints_per_world, over), bool(torch.isfinite(env.batch.qpos).all()) and peak < env.batch.constraints_per_world and over == 0)
