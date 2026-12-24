"""One policy from the start to the end in the training physics (no training), thousands of robots at once, one factor changed at a time.
roll.py OUT.csv POLICY_low.npz BASE N NAME...     BASE: train = every range of new1_z at once; robot = the measured values (see ROBOT)
success as in the exams: block never lost (100 mm or 90 deg for 10 controls), no finger more than 20 deg off its command, within 30 deg and 60 mm at the end."""
import os, sys, time, json, csv
from dataclasses import replace
from pathlib import Path
import numpy as np, torch
for k in ('DEXGYM_RESET_BANK', 'DEXGYM_RESET_RIGID', 'DEXGYM_GAP_RAMP'): os.environ.pop(k, None)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_physical_env
from dexgym.tasks.direct.bimanual_hoi_s0.perception import Perception
from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization
from dexgym.tasks.direct.bimanual_hoi_s0.contact_transfer import ContactTransfer
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import MonitoredPenetrationConfig
out, bundle, basis, n, names = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5:]
asset, model, reference, starts = open_cube1_scene(Path(os.environ['LIBRARY']), os.environ['CLIP'], None, Path(os.environ['Q'])); dev = 'cuda:0'; L = reference.num_states
env = make_physical_env(model, reference, starts, num_envs=n, device=dev, horizon=L-1, termination_config=MonitoredPenetrationConfig())
env.reset_rigid = None; transfer = ContactTransfer(start_translation_m=.008, start_rotation_deg=8., start_noise_probability=1.); env.contact_transfer = transfer; env.contact_guidance = lambda *a, **k: None
LAB = os.environ.get('LAB','s39,h1,x41').split(','); assert n % len(LAB) == 0; M = n//len(LAB); b = np.load(bundle); t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=dev)
def net(pre): return t(b[pre+'norm_mean']), t(b[pre+'norm_std']), [(t(b[f'{pre}w{i}']), t(b[f'{pre}b{i}'])) for i in range(4)]
nets = [net('')]+([net(f'n{i}_') for i in range(1, b['mix'].shape[1])] if 'mix' in b.files else []); mix = b['mix'] if 'mix' in b.files else None
def one(N, o):
    m, s, W = N; x = (o[:, :len(m)]-m)/s
    for i, (w, c) in enumerate(W):
        x = x@w.T+c
        if i < 3: x = torch.nn.functional.elu(x)
    return torch.tanh(x)
NB = len(LAB)
def policy(o, k):   # a block per label: s39, x41, h1 (x41 from the change at 5.8 s), "s39+PART@T" = s39000 with that part of the actions from x41000 from control T on, "h1-PART@T" = joined with that part from s39000
    a = one(nets[0], o); c = one(nets[1], o); w = float(mix[min(k, len(mix)-1)][1]); out_ = a.clone()
    for i_, l_ in enumerate(LAB):
        q_ = slice(i_*M, (i_+1)*M); h_ = (1-w)*a[q_]+w*c[q_]; name_, _, t_ = l_.partition('@'); t_ = int(t_ or 0)
        if name_ == 's39': y = a[q_]
        elif name_ == 'x41': y = c[q_]
        elif name_ == 'h1': y = h_
        else:
            base_, p_ = (name_[:3], name_[4:]) if name_[:3] == 's39' else (name_[:2], name_[3:]); y = (a[q_] if base_ == 's39' else h_).clone()
            if k >= t_:
                for x_ in p_.split('+'): y[:, PARTS[x_]] = (c if base_ == 's39' else a)[q_][:, PARTS[x_]]
        out_[q_] = y
    return out_
def policy_old(o, k):
    if mix is None: return one(nets[0], o)
    w = mix[min(k, len(mix)-1)]; return sum(float(a)*one(N, o) for a, N in zip(w, nets) if a > 0)
P0, D0 = Perception().config, DomainRandomization().config
TRAIN = dict(d={}, p={}, v={}, e=dict(command_delay=.45, command_delay_max=3, arm_calibration=(3., 1.5), object_push=(.01, .8, .025, 5., 25.), object_kicks=(.01, .1, 1.5)))
# measured on the robot, or as near to it as we know: friction 0.32-0.54 (chris: 0.3-0.5), 20-60 ms old poses at 60 Hz, frame noise 0.6 mm / 0.9 deg, control period 20 ms without late commands, no pushes
ROBOT = dict(d=dict(finger_friction=(.25, .55), finger_grip=(1., 1., 1.), joint_friction_deg=(.2, 1.), finger_stiffness=(.8, 1.1), mass=.05, damping=.1, block_edges_mm=(-.1, 0., -.2, 0.)),
             p=dict(object_position_sigma_m=.0004, object_rotation_sigma_rad=np.radians(.6), object_position_bias_m=.002, object_rotation_bias_rad=np.radians(1.5), finger_bias_rad=np.radians(.5), finger_offset_rad=0., finger_zero_deg=(-1., 1.),
                    finger_lag_s=(.005, .04), action_mask=None, wrist_bias_position_m=.002, wrist_bias_rotation_rad=np.radians(.5), arm_spread=.15, gt_object_delay=(1., 2., 1.)),
             v=dict(period_steps=(1., 1.), drift_position_m=.0005, drift_rotation_rad=np.radians(.7), loss_probability=0., spin_error=(0., 0., 1.5)), e=dict(command_delay=0., command_delay_max=3, arm_calibration=None, object_push=None, object_kicks=None))
SAME = {'d': {}, 'p': {}, 'v': {}, 'e': {}}
def V(d={}, p={}, v={}, e={}, hook=None, t={}): return dict(d=d, p=p, v=v, e=e, hook=hook, t=t)
r = np.radians
def late(f, w):
    def h():
        if env.execution is None or not env.command_delay: raise SystemExit('late needs command_delay')
        env.execution['finger_delay'][:] = f; env.execution['wrist_delay'][:] = w
    return h
VAR = dict(base=V(),
 # off: each factor at its best known value, alone
 friction_mean=V(d=dict(finger_friction=(.4, .4), finger_grip=(1., 1., 1.))), friction_measured=V(d=dict(finger_friction=(.32, .54), finger_grip=(1., 1., 1.))), grip_off=V(d=dict(finger_grip=(1., 1., 1.))),
 strength_off=V(d=dict(finger_stiffness=(1., 1.))), strength_85=V(d=dict(finger_stiffness=(.85, 1.15))), jfriction_mean=V(d=dict(joint_friction_deg=(.6, .6))), jfriction_measured=V(d=dict(joint_friction_deg=(.2, 1.))), amps_off=V(d=dict(motor_amps=9.)),
 mass_off=V(d=dict(mass=0.)), damping_off=V(d=dict(damping=0.)), size_off=V(d=dict(block_edges_mm=(-.05, -.05, -.13, -.13))),
 zero_off=V(p=dict(finger_zero_deg=(0., 0.))), zero_1=V(p=dict(finger_zero_deg=(-1., 1.))), zero_15=V(p=dict(finger_zero_deg=(-1.5, 1.5))), offset_off=V(p=dict(finger_offset_rad=0.)), encoder_off=V(p=dict(finger_bias_rad=0., finger_sigma_rad=0.)), lag_off=V(p=dict(finger_lag_s=(.01, .01))), mask_off=V(p=dict(action_mask=None)),
 hand_off=V(p=dict(wrist_bias_position_m=0., wrist_bias_rotation_rad=0.)), hand_2=V(p=dict(wrist_bias_position_m=.002, wrist_bias_rotation_rad=r(.5))), arm_spread_off=V(p=dict(arm_spread=0.)), wrist_noise_off=V(p=dict(wrist_position_sigma_m=0., wrist_rotation_sigma_rad=0., wrist_linear_velocity_sigma=0., wrist_angular_velocity_sigma=0.)),
 pose_noise_off=V(p=dict(object_position_sigma_m=0., object_rotation_sigma_rad=0.)), pose_bias_off=V(p=dict(object_position_bias_m=0., object_rotation_bias_rad=0.)), pose_drift_off=V(v=dict(drift_position_m=0., drift_rotation_rad=0., spin_error=(0., 0., 0.))), pose_loss_off=V(v=dict(loss_probability=0.)),
 pose_delay_1=V(p=dict(gt_object_delay=(1., 1., 1.))), pose_60hz=V(v=dict(period_steps=(1., 1.))), pose_measured=V(p=ROBOT['p'] and {k: ROBOT['p'][k] for k in ('object_position_sigma_m', 'object_rotation_sigma_rad', 'object_position_bias_m', 'object_rotation_bias_rad', 'gt_object_delay')}, v=ROBOT['v']),
 late_off=V(e=dict(command_delay=0.)), calibration_off=V(e=dict(arm_calibration=None)), push_off=V(e=dict(object_push=None)), kick_off=V(e=dict(object_kicks=None)),
 # edge: the factor at the end of its training range, for every robot
 friction_020=V(d=dict(finger_friction=(.2, .2), finger_grip=(1., 1., 1.))), friction_025=V(d=dict(finger_friction=(.25, .25), finger_grip=(1., 1., 1.))), friction_030=V(d=dict(finger_friction=(.3, .3), finger_grip=(1., 1., 1.))), friction_050=V(d=dict(finger_friction=(.5, .5), finger_grip=(1., 1., 1.))), friction_066=V(d=dict(finger_friction=(.66, .66), finger_grip=(1., 1., 1.))), friction_100=V(d=dict(finger_friction=(1., 1.), finger_grip=(1., 1., 1.))),
 strength_030=V(d=dict(finger_stiffness=(.3, .3))), strength_050=V(d=dict(finger_stiffness=(.5, .5))), strength_070=V(d=dict(finger_stiffness=(.7, .7))), strength_random=V(d=dict(finger_stiffness=(.3, 1.1))), jfriction_180=V(d=dict(joint_friction_deg=(1.8, 1.8))), jfriction_random=V(d=dict(joint_friction_deg=(.15, 1.8))), mass_84=V(d=dict(mass=.2)), damping_30=V(d=dict(damping=.3)), size_small=V(d=dict(block_edges_mm=(-2.15, -2.15, -2.23, -2.23))),
 zero_3=V(p=dict(finger_zero_deg=(-3., 3.))), zero_p3=V(p=dict(finger_zero_deg=(3., 3.))), zero_m3=V(p=dict(finger_zero_deg=(-3., -3.))), offset_2=V(p=dict(finger_offset_rad=.035)), encoder_1=V(p=dict(finger_bias_rad=.02)), lag_060=V(p=dict(finger_lag_s=(.06, .06))), lag_110=V(p=dict(finger_lag_s=(.11, .11))), mask_on=V(p=dict(action_mask=(.15, 5., 5.))), hand_4=V(p=dict(wrist_bias_position_m=.004, wrist_bias_rotation_rad=r(1.))),
 arm_lag_140=V(p=dict(arm_lag_s=.14, arm_spread=0.)), arm_lag_060=V(p=dict(arm_lag_s=.06, arm_spread=0.)), pose_noise_2=V(p=dict(object_position_sigma_m=.002, object_rotation_sigma_rad=r(2.))), pose_bias_5=V(p=dict(object_position_bias_m=.005, object_rotation_bias_rad=r(4.))), pose_drift_15=V(v=dict(drift_position_m=.0015, drift_rotation_rad=r(2.), spin_error=(0., 0., 5.))), pose_delay_3=V(p=dict(gt_object_delay=(3., 3., 1.))), pose_delay_8=V(p=dict(gt_object_delay=(8., 8., 1.))), pose_20hz=V(v=dict(period_steps=(2.5, 2.5))), pose_loss=V(v=dict(loss_probability=.12)),
 late_random=V(e=dict(command_delay=.45)), late_33=V(e=dict(command_delay=1.), hook=late(3, 3)), late_30=V(e=dict(command_delay=1.), hook=late(3, 0)), late_03=V(e=dict(command_delay=1.), hook=late(0, 3)), late_11=V(e=dict(command_delay=1.), hook=late(1, 1)), calibration_3=V(e=dict(arm_calibration=(3., 1.5))), push_on=V(e=dict(object_push=(.01, .8, .025, 5., 25.))), kick_on=V(e=dict(object_kicks=(.01, .1, 1.5))),
 spread_off=V(t=dict(wrist_spread_m_per_side=0.)), spread_4=V(t=dict(wrist_spread_m_per_side=.004)), start_off=V(t=dict(start_noise_probability=0.)),
 hold=V(hook='hold'))
B = TRAIN if basis == 'train' else ROBOT


def fly(name, seed):
    v = VAR[name]; d = {**B['d'], **v['d']}; p = {**B['p'], **v['p']}; w = {**B['v'], **v['v']}; e = {**B['e'], **v['e']}
    if basis == 'robot' and 't' in v and 'wrist_spread_m_per_side' not in v['t']: v = dict(v, t=dict(v['t'], wrist_spread_m_per_side=0.))
    env.perception = q = Perception(replace(P0, **p, vision=replace(P0.vision, **w))); q.scale = q.arm_scale = 1.; q.set_gap(10, dev); env.perception.contact_transfer = (replace(transfer, **v.get('t', {})), env.hand_object_geometry); env.domain = DomainRandomization(replace(D0, **d)); env.domain.gap = 1.
    for k, x in e.items(): setattr(env, k, x)
    env.rng.manual_seed(seed); torch.manual_seed(seed); env.push_left = env.push_wrench = None; env.batch.training_object_wrench.zero_() if hasattr(env.batch, 'training_object_wrench') else None
    env.reset(torch.zeros(n, dtype=torch.long, device=dev))
    if callable(v['hook']): v['hook']()
    if v['hook'] == 'hold':   # three times in the run one or two whole fingers (three bending joints) stand 3 to 7 deg off their command for 0.1 to 0.4 s
        g = torch.Generator(dev).manual_seed(seed); T = 720; H = torch.zeros((n, T, 10), device=dev); k0 = torch.arange(T, device=dev)[None]
        for i in range(3):
            a = torch.randint(40, 650, (n, 1), generator=g, device=dev); l = torch.randint(5, 21, (n, 1), generator=g, device=dev); on = ((k0 >= a) & (k0 < a+l)).float()
            for j in range(2):
                f = torch.nn.functional.one_hot(torch.randint(10, (n,), generator=g, device=dev), 10).float(); s = (3+4*torch.rand((n, 1), generator=g, device=dev))*(2*(torch.rand((n, 1), generator=g, device=dev) < .5)-1.)*((torch.rand((n, 1), generator=g, device=dev) < .5) if j else 1.); H += on[..., None]*(f*s)[:, None]
        base_cmd = q.hand_command; bend = (torch.arange(40, device=dev) % 4 != 1).float(); clock = [0]; q.hand_command = lambda st, c: base_cmd(st, c)+torch.deg2rad(H[:, min(clock[0], T-1)]).repeat_interleave(4, -1)*bend
    dom, per, ps = env.domain, q, env.perception_state.clone(); ep = q.episode(ps); X = {}
    alive = torch.ones(n, dtype=torch.bool, device=dev); good = torch.zeros(n, dtype=torch.bool, device=dev); at = torch.full((n,), -1, device=dev); worst = torch.zeros(n, device=dev); why = {}
    if basis == 'train':   # the draws of every robot, for the regression
        c = lambda x: x.detach().float().cpu().numpy(); X = dict(friction=c(dom.finger_friction*.7), jfriction=c(torch.rad2deg(dom.joint_friction)), strength=c(dom.finger_stiffness), factors=c(dom.factors), edges=c(dom.block_edges), pose_bias=c(ep['position_bias']*1000), rot_bias=c(torch.rad2deg(ep['rotation_bias'])), encoder=c(torch.rad2deg(ep['finger_bias'])),
            hand_mm=c(ep['wrist_position_bias']*1000), hand_deg=c(torch.rad2deg(ep['wrist_rotation_bias'])), delay=c(ep['gt_delay']), zero=c(torch.rad2deg(q.finger_zero(ps))[:, ::4]), f_late=c(env.execution['finger_delay']), w_late=c(env.execution['wrist_delay']), cal_mm=c(env.execution['offset']*1000), cal_deg=c(torch.rad2deg(env.execution['turn'])))
        from dexgym.tasks.direct.bimanual_hoi_s0.perception import hash_uniform, _SEED, _EPISODE
        k = torch.full((n,), _EPISODE, dtype=torch.int64, device=dev); s = ps[:, _SEED].round(); X.update(lag=c(hash_uniform(s, k, torch.arange(64, 66, device=dev))), arm=c(hash_uniform(s, k, torch.arange(60, 63, device=dev))), offset=c(hash_uniform(s, k, torch.arange(600, 640, device=dev))))
    for k in range(int(os.environ.get('STEPS', L-1+10))):
        if v['hook'] == 'hold': clock[0] = k
        s = env.step(policy(env._observation(), k)); deg = torch.rad2deg(s.error[1]); mm = 1000*s.error[0]; done = alive & s.transition.done; fail = alive & s.transition.failure
        worst = torch.where(alive, torch.maximum(worst, deg), worst); at = torch.where(fail, k, at); good |= done & ~fail & (deg <= 30) & (mm < 60); why['stop_or_drop'] = why.get('stop_or_drop', 0)+int((fail & s.dropped).sum()); alive = alive & ~done
        if not bool(alive.any()): break
    return good, at, worst, why, X


PARTS = dict(rw=[43,44,45,49,50,51], lw=[40,41,42,46,47,48], rthumb=[20,21,22,23], rindex=[24,25,26,27], rmid=[28,29,30,31], rring=[32,33,34,35], rlit=[36,37,38,39], rh=list(range(20,40)), lh=list(range(20)), lthumb=[0,1,2,3], lrest=list(range(4,20)))
# --- three blocks of worlds with the same draws: s39000 | joined | x41000 (the two networks of the joined bundle)
_r, _rn, _ri = torch.rand, torch.randn, torch.randint
def tri(f):
    def g(*a, **k):
        if f is _ri:
            size = tuple(a[-1])
            return f(*a[:-1], (M, *size[1:]), **k).repeat(NB, *[1]*(len(size)-1)) if size[0] == n else f(*a, **k)
        size = tuple(a[0]) if len(a) == 1 and not isinstance(a[0], int) else a
        if size[0] != n: return f(*a, **k)
        x = f(M, *size[1:], **k); return x.repeat(NB, *[1]*(x.ndim-1))
    return g
def wide(spec, seed):
    g = torch.Generator(dev).manual_seed(seed+1000); u = lambda *q: _r((M, *q), generator=g, device=dev); X = {}
    f = lambda k, *q: spec[k][0]+(spec[k][1]-spec[k][0])*u(*q)
    for k, q in dict(friction=(10,), strength=(10,), zero=(10,), zero_joint=(40,), jfriction=(40,), hand_mm=(2, 3), hand_deg=(2, 3), pose_mm=(3,), pose_deg=(3,), mass=(1,), edges=(2,), com_mm=(3,)).items(): X[k] = f(k, *q)
    for op in ('set', 'mul', 'add'):       # "zero:7": value for one column of that factor
        for k, v in (spec.get(op) or {}).items():
            name, i = k.split(':'); c = X[name].view(M, -1); i = slice(None) if i == '*' else int(i); c[:, i] = v if op == 'set' else c[:, i]*v if op == 'mul' else c[:, i]+v
    return X
def fly3(spec, seed):
    d, p, w, e = {**B['d'], **(spec.get('d') or {})}, {**B['p'], **(spec.get('p') or {})}, {**B['v'], **(spec.get('v') or {})}, B['e']; torch.rand, torch.randn, torch.randint = tri(_r), tri(_rn), tri(_ri)
    env.perception = q = Perception(replace(P0, **p, vision=replace(P0.vision, **w))); q.scale = q.arm_scale = 1.; q.set_gap(10, dev); env.perception.contact_transfer = (replace(transfer, wrist_spread_m_per_side=0.), env.hand_object_geometry); env.domain = dom = DomainRandomization(replace(D0, **d)); dom.gap = 1.
    for k, x in e.items(): setattr(env, k, x)
    env.rng.manual_seed(seed); torch.manual_seed(seed); env.push_left = env.push_wrench = None
    X = wide(spec, seed); Y = {k: v.repeat(NB, *[1]*(v.ndim-1)) for k, v in X.items()}; bend = (torch.arange(40, device=dev) % 4 != 1).float()
    zero = torch.deg2rad(Y['zero'].repeat_interleave(4, -1)*bend+Y['zero_joint']); q.finger_zero = lambda st: zero; ep0 = q.episode
    def episode(st):
        o = ep0(st); o['wrist_position_bias'] = Y['hand_mm']/1000; o['wrist_rotation_bias'] = torch.deg2rad(Y['hand_deg']); o['position_bias'] = Y['pose_mm']/1000; o['rotation_bias'] = torch.deg2rad(Y['pose_deg']); return o
    q.episode = episode; dr0 = dom.reset
    if spec.get('band', 11.46):   # as installed on the robot: the sent finger command stays within this many deg of the reading (pose_core.py); what the policy remembers is not clipped; no stop for the unclipped command
        hc0, bd = q.hand_command, float(np.radians(spec.get('band', 11.46))); q.hand_command = lambda st, c: torch.minimum(torch.maximum(hc0(st, c), env._state.finger_q-bd), env._state.finger_q+bd)
        from dexgym.tasks.direct.bimanual_hoi_s0 import mdp as _mdp; _mdp.FINGER_STOP = (1000., 999., .1)
    def dreset(E, mask, frames=None):
        dr0(E, mask, frames); dom.finger_friction = Y['friction']/.7; dom.finger_stiffness = Y['strength']; dom.joint_friction = torch.deg2rad(Y['jfriction']); dom.factors[:, 0] = dom.finger_friction.mean(-1); dom.factors[:, 1] = Y['mass'][:, 0]; dom.block_edges = Y['edges']
        E.batch.set_domain(dom.factors, **dom.hand()); E.batch.set_block_edges(dom.block_edges, 0.)
    dom.reset = dreset; env.reset(torch.zeros(n, dtype=torch.long, device=dev)); o = env._observation()
    if os.environ.get('STEPS'): print('paired: block', bool((env._state.object_pose[:M] == env._state.object_pose[M:2*M]).all()), 'observations', float((o[:M]-o[M:2*M]).abs().max()), flush=True)
    alive = torch.ones(n, dtype=torch.bool, device=dev); good = torch.zeros(n, dtype=torch.bool, device=dev); at = torch.full((n,), -1, device=dev); E = []; Z = []
    for k in range(int(os.environ.get('STEPS') or L-1+10)):
        s = env.step(policy(env._observation(), k)); deg = torch.rad2deg(s.error[1]); mm = 1000*s.error[0]; done = alive & s.transition.done; fail = alive & s.transition.failure
        if k % 5 == 4:   # features as in the robot records: wrist command, measured wrist, finger command, measured finger, block pose, all in the reference frame
            c = s.action.issued; st = s.state; Z.append(torch.where(alive[:, None], torch.cat((deg[:, None], c.wrist_pose.flatten(1), st.wrist_pose.flatten(1), c.finger_q, st.finger_q-zero, st.object_pose), -1), torch.nan).half().cpu())
        at = torch.where(fail, k, at); good |= done & ~fail & (deg <= 30) & (mm < 60); alive = alive & ~done
        if not bool(alive.any()): break
    torch.rand, torch.randn, torch.randint = _r, _rn, _ri; return good, at, torch.stack(Z, 1), X
print('ready', flush=True)
for item in names:
    name, _, seed = item.partition('@'); seed = int(seed or 7); spec = json.load(open(name)); t0 = time.time(); good, at, Z, X = fly3(spec, seed); G = good.view(NB, M).cpu().numpy(); A = at.view(NB, M).cpu().numpy()/50; res = []
    for i, l in enumerate(LAB): a = A[i]; res.append(f"{l} {G[i].sum()}/{M} lost <5.8 {((a >= 0) & (a < 5.8)).sum()} 5.8-9.5 {((a >= 5.8) & (a < 9.5)).sum()} >9.5 {(a >= 9.5).sum()} end off {((a < 0) & ~G[i]).sum()}")
    print('RESULT', Path(name).stem, seed, ' | '.join(res), f'| {time.time()-t0:.0f} s', flush=True)
    np.savez(out+f'_{Path(name).stem}_{seed}.npz', good=G, at=A, z=Z.view(NB, M, *Z.shape[1:]).numpy(), **{k: v.cpu().numpy() for k, v in X.items()})
