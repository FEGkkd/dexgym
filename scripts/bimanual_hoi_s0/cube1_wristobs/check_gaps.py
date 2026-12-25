"""Checks of the gap options in the training physics, no training. Through sim2sim/run.sh or remote.sh host.sh, card 1.
check_gaps.py dump OUT.npz    a few controls with the present environment variables: same file from old and new code = nothing changed when off
check_gaps.py on              every gap reaches the simulated hand as asked, native and Warp agree, no solver overflow"""
import os, sys
if os.environ.get('DEXGYM_SRC'): sys.path.insert(0, os.environ['DEXGYM_SRC'])
from dataclasses import replace
from pathlib import Path
import numpy as np, torch
import dexgym; print('code', dexgym.__file__)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_physical_env
from dexgym.tasks.direct.bimanual_hoi_s0.perception import Perception
from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization
from dexgym.tasks.direct.bimanual_hoi_s0 import sim_batch
import warp as wp

asset, model, reference, starts = open_cube1_scene(Path(os.environ['LIBRARY']), os.environ['CLIP'], None, Path(os.environ['Q']))
n = 256; env = make_physical_env(model, reference, starts, num_envs=n, device='cuda:0', horizon=30)
env.perception = Perception(); env.perception.scale = env.perception.arm_scale = 1.; env.domain = DomainRandomization()
starts = torch.as_tensor(env.starts, device='cuda:0'); frames = starts[torch.arange(n, device='cuda:0') * 2 % len(starts)]
env.reset(frames); p, state = env.perception, env._state; ps = env.perception_state.clone(); step = torch.full((n,), 3, device='cuda:0')
g = torch.Generator('cuda:0').manual_seed(3); out = {}


def roll(controls):
    peak = 0
    for k in range(controls):
        env.step(.3 * torch.randn((n, 52), generator=g, device='cuda:0'))
        peak = max(peak, int(wp.to_torch(env.batch.data.nefc).max()))
        if k == 0: out.update(first_q=env.batch.state().finger_q.cpu().numpy(), first_cmd=env.sent_command.finger_q.cpu().numpy())
    return peak


if sys.argv[1] == 'dump':
    seen = p.perceive(state, ps, step)
    out.update(factors=env.domain.factors.cpu().numpy(), command=p.hand_command(ps, state.finger_q + .05).cpu().numpy(), reading=seen.finger_q.cpu().numpy(), cube=seen.object_in_wrist.cpu().numpy(), pending=ps.cpu().numpy(), config=np.array([str(p.config.to_dict()), str(env.domain.config.to_dict())]))
    print('peak constraint rows', roll(3)); np.savez(sys.argv[2], **out); sys.exit()

ok = lambda text, good: print('ok  ' if good else 'FAIL', text)
nominal, m, l = model, env.model, env.batch.layout; act = np.asarray(l.actuator_ids); dof = np.asarray(l.finger_qvel); c = env.domain.config
f = lambda name: wp.to_torch(getattr(env.batch._model, name)).cpu().numpy()
gain = f('actuator_gainprm')[:, act, 0]; k = (gain / nominal.actuator_gainprm[act, 0]).reshape(n, 10, 4); lo, hi = c.finger_stiffness
ok('finger stiffness x %.2f to %.2f, one value per finger' % (k.min(), k.max()), k.min() > lo - 1e-3 and k.max() < hi + 1e-3 and np.ptp(k, axis=2).max() < 1e-4 and np.median(k[..., 0].std(1)) > .08 and np.allclose(f('actuator_biasprm')[:, act, 1], -gain))
top = f('actuator_forcerange')[:, act]; lim = np.degrees(top[..., 1] / gain).reshape(n, 10, 4); want = np.minimum(gain * c.motor_amps / np.tile((10., 10., 14., 10.), 10), nominal.actuator_forcerange[act, 1])
ok('motor limit %.1f A' % c.motor_amps, np.allclose(top[..., 1], want, rtol=1e-4) and np.allclose(top[..., 0], -want, rtol=1e-4)); print('     command error at the motor limit, deg: thumb', lim[0, 0].round(1).tolist(), 'index', lim[0, 1].round(1).tolist(), '| nominal', np.degrees(nominal.actuator_forcerange[act, 1] / nominal.actuator_gainprm[act, 0]).reshape(10, 4)[1].round(1).tolist())
if os.environ.get('DEXGYM_FINGER_KV'):   # damping factors per joint, on top of the random damping of the whole hand
    kv = np.array([float(x) for x in os.environ['DEXGYM_FINGER_KV'].split(',')]); have = f('actuator_biasprm')[:, act, 2] / nominal.actuator_biasprm[act, 2]; rel = have / kv; ms = 1000 * f('actuator_biasprm')[:, act, 2] / f('actuator_biasprm')[:, act, 1]
    ok('finger damping factors %.2f to %.2f, the rest of the damping %.2f to %.2f is common to a world; damping/stiffness %.0f to %.0f ms, before %.0f to %.0f ms' % (kv.min(), kv.max(), rel.min(), rel.max(), np.percentile(ms, 1), np.percentile(ms, 99), *np.percentile(1000 * nominal.actuator_biasprm[act, 2] / nominal.actuator_biasprm[act, 1], (0, 100))), np.ptp(rel, axis=1).max() < 1e-3 and rel.min() > .5 and rel.max() < 1.5)
fr = np.degrees(f('dof_frictionloss')[:, dof] / f('actuator_gainprm')[:, act, 0]); lo, hi = c.joint_friction_deg
ok('joint friction %.2f to %.2f deg, %d different values' % (fr.min(), fr.max(), len(np.unique(fr.round(5)))), fr.min() > lo - 1e-3 and fr.max() < hi + 1e-3 and fr.std(0).min() > .1 and fr.std(1).min() > .1)
if os.environ.get('DEXGYM_FINGER_SPRING'):
    slope, rest = c.__class__ and __import__('dexgym.tasks.direct.bimanual_hoi_s0.domain', fromlist=['x']).finger_spring(); jn = m.dof_jntid[dof[::4]]; hard = f('jnt_stiffness'); hard = np.broadcast_to(hard, (n, m.njnt)) if hard.ndim == 1 or hard.shape[0] == 1 else hard
    if os.environ.get('DEXGYM_LITTLE_SPRING'):
        ls, lr = __import__('dexgym.tasks.direct.bimanual_hoi_s0.domain', fromlist=['x']).little_spring(); jl = m.dof_jntid[dof[17::20]]
        ok('glove pull on the two little fingers sideways: %.4f Nm/rad towards %.0f deg, joints %s' % (hard[:, jl].mean(), lr, [m.joint(int(i)).name for i in jl]), np.allclose(hard[:, jl], ls * nominal.actuator_gainprm[act[17::20], 0], rtol=1e-4) and np.allclose(np.broadcast_to(f('qpos_spring'), (n, m.nq))[:, m.jnt_qposadr[jl]], np.radians(lr), atol=1e-5))
        hard = hard.copy(); hard[:, jl] = nominal.jnt_stiffness[jl]
    ok('glove spring on the ten root joints: %.4f Nm/rad on average, towards %.0f deg, other joints without' % (hard[:, jn].mean(), rest), np.allclose(hard[:, jn], slope * nominal.actuator_gainprm[act[::4], 0], rtol=1e-4) and np.allclose(np.broadcast_to(f('qpos_spring'), (n, m.nq))[:, m.jnt_qposadr[jn]], np.radians(rest), atol=1e-5) and abs(np.delete(hard, jn, 1)[:, [i for i in range(m.njnt - 10)]]).max() == abs(np.delete(nominal.jnt_stiffness, jn)).max())
ok('friction outside the finger joints 0', abs(np.delete(f('dof_frictionloss'), dof, 1)).max() == 0)
geoms, finger = (np.asarray(x) for x in sim_batch.finger_geoms(m)); mu = f('geom_friction')[:, geoms, 0]; per = np.stack([mu[:, finger == k][:, 0] for k in range(10)], 1); lo, hi = c.finger_friction; grip = c.finger_grip or (1., 1.); lo, hi = lo*grip[0], hi*grip[1]
if c.finger_grip: print('     grip: mean friction of the fingers per world %.2f to %.2f, spread between worlds %.2f' % (per.mean(1).min(), per.mean(1).max(), per.mean(1).std())); ok('some hands hold all fingers better, others none', per.mean(1).max() > 1.5*per.mean(1).min() and np.corrcoef(per[:, 0], per[:, 9])[0, 1] > .3)
ok('finger friction %.3f to %.3f, one value per finger' % (mu.min(), mu.max()), lo - 1e-4 < mu.min() and mu.max() < hi + 1e-4 and all(np.ptp(mu[:, finger == k], axis=1).max() < 1e-6 for k in range(10)) and np.median(per.std(1)) > .05)
print('     nominal finger friction', sorted({float(x) for x in nominal.geom_friction[geoms, 0]}), 'spread inside a finger %.1e' % max(np.ptp(mu[:, finger == k], axis=1).max() for k in range(10)), 'smallest spread between fingers %.3f' % per.std(1).min(), 'bounds', mu.min() - lo, hi - mu.max())
palm = [i for i in range(m.ngeom) if 'palm' in m.geom(i).name and m.geom_priority[i] == 1]; ok('palm friction is the mean of the fingers (%d palms)' % len(palm), np.allclose(f('geom_friction')[:, palm, 0], per.mean(1)[:, None], atol=1e-4))
ok('soft skin on %d finger geoms %s, other geoms unchanged' % (len(geoms), m.geom_solimp[geoms[0], :3].tolist()), np.allclose(m.geom_solimp[geoms, :3], [(k := [float(x) for x in os.environ['DEXGYM_FINGER_SKIN'].split(',')])[0], .95, k[1]/1000]) and np.array_equal(np.delete(m.geom_solimp, geoms, 0), np.delete(nominal.geom_solimp, geoms, 0)))
q = Perception(replace(p.config, finger_zero_deg=None, hand_reach_deg=None)); q.scale = q.arm_scale = 1.; zero = p.finger_zero(ps); z = np.degrees(zero.cpu().numpy()).reshape(n, 10, 4)
ok('finger zero %.2f to %.2f deg, same for the three bending joints, 0 sideways' % (z.min(), z.max()), np.ptp(z[..., [0, 2, 3]], axis=2).max() < 1e-4 and abs(z[..., 1]).max() == 0 and z[..., 0].std(1).min() > .3)
if os.environ.get('DEXGYM_HAND_OFFSET'):   # each hand sits off where the arm believes it: the readings carry it, a command to the believed place moves the hand nowhere
    from dexgym.tasks.direct.bimanual_hoi_s0.mdp import log_so3, quaternion_product, conjugate
    r = Perception(replace(p.config, wrist_bias_position_m=0., wrist_bias_rotation_rad=0.)); r.scale = r.arm_scale = 1.; e = p.episode(ps); mm = 1000 * e['wrist_position_bias'].cpu().numpy(); a_, b_ = p._perceive_from_wrists(state, ps, step), r._perceive_from_wrists(state, ps, step)
    ok('hand offset within %.1f mm per axis, each hand on its own (correlation %.2f)' % (abs(mm).max(), np.corrcoef(mm[:, 0, 0], mm[:, 1, 0])[0, 1]), abs(mm).max() <= 1000 * p.config.wrist_bias_position_m + 1e-4 and mm.std((0)).min() > .4 * 1000 * p.config.wrist_bias_position_m)
    ok('the wrist readings carry it', torch.allclose(a_.wrist_pose[..., :3] - b_.wrist_pose[..., :3], e['wrist_position_bias'], atol=1e-5))
    x0 = p.reset(torch.zeros_like(ps), torch.ones(n, dtype=torch.bool, device='cuda:0'), torch.arange(n, device='cuda:0') + 5, state); y0 = r.reset(torch.zeros_like(ps), torch.ones(n, dtype=torch.bool, device='cuda:0'), torch.arange(n, device='cuda:0') + 5, state)
    c0, c1 = (h._cube_in_wrists(state, z_, step * 0, h.episode(z_)).view(n, 2, 7) for h, z_ in ((p, x0), (r, y0))); shift = 1000 * (c0 - c1)[..., :3].norm(dim=-1).cpu().numpy(); ok('the block seen from each wrist moves with it: %.1f mm on average, at most %.1f' % (shift.mean(), shift.max()), .5 * mm.std() < shift.mean() < 8 * mm.std())
    believed = torch.cat((state.wrist_pose[..., :3] + e['wrist_position_bias'], quaternion_product((lambda v: torch.cat((torch.sin(v.norm(dim=-1, keepdim=True) / 2) * v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9), torch.cos(v.norm(dim=-1, keepdim=True) / 2)), -1))(e['wrist_rotation_bias']), state.wrist_pose[..., 3:])), -1)
    kept = p.sent_wrist(ps, state.wrist_pose, believed, tracking=state); ok('a command to the believed place leaves the hand where it is (%.3f mm, %.3f deg)' % (1000 * (kept - state.wrist_pose)[..., :3].abs().max(), np.degrees(log_so3(quaternion_product(kept[..., 3:], conjugate(state.wrist_pose[..., 3:]))).abs().max().item())), (kept - state.wrist_pose)[..., :3].abs().max() < 1e-5)
cmd = state.finger_q + .05; ok('the command carries it', torch.allclose(p.hand_command(ps, cmd) - q.hand_command(ps, cmd), zero, atol=1e-5)); ok('the reading hides it', torch.allclose(q._perceive_from_wrists(state, ps, step).finger_q - p._perceive_from_wrists(state, ps, step).finger_q, zero, atol=1e-5))
peak = roll(100); over = int((wp.to_torch(env.batch.data.overflow) != 0).sum()); depth = float(env.batch.penetration_substep_m.amax()) * 1000 if hasattr(env.batch, 'penetration_substep_m') else float('nan')
ok('100 controls of %d worlds: finite, constraint rows at most %d of %d, overflow %d' % (n, peak, env.batch.constraints_per_world, over), bool(torch.isfinite(env.batch.qpos).all()) and peak < env.batch.constraints_per_world and over == 0)
if p.config.action_mask is not None:   # random action masking, on the running perception state alone
    prob, joints, longest = p.config.action_mask; x = p.reset(torch.zeros_like(ps), torch.ones(n, dtype=torch.bool, device='cuda:0'), torch.arange(n, device='cuda:0') + 5, state); rows, held = [], True
    from dexgym.tasks.direct.bimanual_hoi_s0 import perception as P
    for k in range(1, 401):
        fz = p.frozen_joints(x); cmd = state.finger_q + .1 * torch.randn((n, 40), generator=g, device='cuda:0'); before = x[:, P._PENDING]; sent = p.sent_finger(x, cmd); free = q.sent_finger(x, cmd); rows.append(fz); on = fz
        q_free = Perception(replace(p.config, action_mask=None)); q_free.scale = q_free.arm_scale = 1.; held &= torch.equal(sent[on], before[on]) and torch.equal(sent[~on], q_free.sent_finger(x, cmd)[~on]); x = p.advance(x, state, torch.full((n,), k, device='cuda:0'), cmd)
    F = torch.stack(rows).cpu().numpy(); many = F.sum(2); runs = []; new = 0; idle = 0
    for w in range(n):
        k = 0
        while k < 400:
            if not many[k, w]: idle += 1; k += 1; continue
            e = k
            while e < 400 and many[e, w] and (F[e, w] == F[k, w]).all(): e += 1
            if e < 400: runs.append(e - k)
            new += 1; k = e
    want = prob * (1 + longest) / 2 / (1 - prob + prob * (1 + longest) / 2)
    ok('action masking: %s joints at once, runs of %d to %d controls (mean %.2f), some joint frozen %.1f %% of the time (expected %.1f), start rate %.3f, joints hit %.2f to %.2f times the mean' % (sorted(set(many.ravel().tolist())), min(runs), max(runs), np.mean(runs), 100 * (many > 0).mean(), 100 * want, new / (new + idle), F.mean((0, 1)).min() / F.mean(), F.mean((0, 1)).max() / F.mean()), set(many.ravel().tolist()) == {0, int(joints)} and min(runs) == 1 and max(runs) == longest and abs((many > 0).mean() - want) < .01)
    ok('frozen joints keep the last command, the others are untouched', held)
os.environ['DEXGYM_GAP_RAMP'] = '100,200'; p.set_gap(100, 'cuda:0')   # imagination runs in a captured graph: it must follow the ramp too
cmd = state.finger_q + .05; masked = p.reset(torch.zeros_like(ps), torch.ones(n, dtype=torch.bool, device='cuda:0'), torch.arange(n, device='cuda:0') + 5, state); graph = torch.cuda.CUDAGraph()
def imagined():
    x = masked.clone(); sent = []
    for k in range(1, 9): sent.append(p.hand_command(x, cmd)); x = p.advance(x, state, torch.full_like(step, k), cmd)
    return torch.stack(sent)
imagined(); torch.cuda.synchronize()
with torch.cuda.graph(graph): captured = imagined()
same = []
for it in (100, 150, 200, 260): p.set_gap(it, 'cuda:0'); graph.replay(); torch.cuda.synchronize(); a = captured.clone(); same.append((a - imagined()).abs().max().item()); moved = a if it == 100 else moved; far = (a - moved).abs().max().item()
ok('a captured graph follows the ramp (largest difference to the direct result %.1e, commands move by up to %.1f deg)' % (max(same), np.degrees(far)), max(same) < 1e-6 and far > .02)
del os.environ['DEXGYM_GAP_RAMP']; p.gap = 1.
d = env.domain; every_world = torch.ones(n, dtype=torch.bool, device='cuda:0')
for level in (0., .5):  # the ramp
    d.gap = p.gap = level; d.reset(env, every_world); k = (f('actuator_gainprm')[:, act, 0] / nominal.actuator_gainprm[act, 0]); mu = f('geom_friction')[:, geoms, 0]; fr = np.degrees(f('dof_frictionloss')[:, dof] / f('actuator_gainprm')[:, act, 0]); z = np.degrees(p.finger_zero(ps).cpu().numpy())
    want = [1 + level * (c.finger_stiffness[0] - 1), 1 + level * (c.finger_stiffness[1] - 1), (.45 + level * (c.finger_friction[0] - .45)) * (1 + level * (grip[0] - 1)), (.65 + level * (c.finger_friction[1] - .65)) * (1 + level * (grip[1] - 1)), level * c.joint_friction_deg[1], level * p.config.finger_zero_deg[0], level * p.config.finger_zero_deg[1]]
    have = [k.min(), k.max(), mu.min(), mu.max(), fr.max(), z.min(), z.max()]; ok('ramp level %.1f: stiffness %.2f-%.2f, friction %.2f-%.2f, joint friction to %.2f deg, zero %.2f to %.2f deg' % (level, *have), np.allclose(have, want, atol=.03 if not c.finger_grip else .09))
d.gap = p.gap = 1.; d.reset(env, every_world)
# one world on both engines, open loop from the same state with the same commands
env.reset(frames); s = env._state; nat = sim_batch.NativeBatch(m, 1); cpu = lambda x: x[:1].cpu(); d = env.domain
nat.set_domain(cpu(d.factors), **{a: b.cpu() if a == 'motor_rad' else cpu(b) for a, b in d.hand().items()}); nat.set_gravity(1.); env.batch.set_gravity(1.)
if d.block_edges is not None: nat.set_block_edges(cpu(d.block_edges).float())
start = env.batch.state(); every = torch.ones(1, dtype=torch.bool); nat.reset(every, *(cpu(x) for x in (start.finger_q, start.finger_qd, start.wrist_pose, start.wrist_twist, start.object_pose, start.object_twist)))
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import Command
worst = 0.
for k in range(30):
    i = (frames + k).clamp_max(reference.num_states - 1); ref_q = torch.as_tensor(np.asarray(reference.q_ref), device='cuda:0', dtype=torch.float32)[i]; ref_w = torch.as_tensor(np.asarray(reference.wrist_pose_ref), device='cuda:0', dtype=torch.float32)[i]
    env.batch.step(Command(ref_q, ref_w)); nat.step(Command(cpu(ref_q), cpu(ref_w))); worst = max(worst, float((env.batch.state().finger_q[0].cpu() - nat.state().finger_q[0]).abs().max()))
ok('native and Warp fingers within %.3f deg over 30 controls' % np.degrees(worst), np.degrees(worst) < .5)
