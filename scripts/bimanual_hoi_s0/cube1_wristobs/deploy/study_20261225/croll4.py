"""croll.py OUT_TAG SPEC.json : many schedules of networks at once in the training physics with the hands as measured on the robot. No training.
SPEC: {"m": robots per group, "seed": s, "until": controls, "groups": [{"name":..., "nets": [[first control, net], ...], "ramp": 10, "mu": [lo,hi], ...options}]}
All groups get the same m robots (same draws: hands, friction quantiles, start of the block, sensing seeds). Options per group:
 mu [lo,hi] friction per finger; add 0/1 hand offset fitted from contacts (ARM_ADD of the exam) default 1; zsd factor on the finger zero uncertainty (default 1); kfr factor on joint friction (1.35); stiff [lo,hi]
 start [mm lo, mm hi, deg lo, deg hi]; gap [control lo, hi, length]: poses held; swap 1: after the gap the ends stay swapped 'swapfor' controls; stall [control lo, hi, extra controls]: the arms and hands keep the last command that long"""
import os, sys, json, time
from dataclasses import replace
from pathlib import Path
import numpy as np, torch
for k in ('DEXGYM_RESET_BANK', 'DEXGYM_RESET_RIGID', 'DEXGYM_GAP_RAMP'): os.environ.pop(k, None)
from scipy.spatial.transform import Rotation as Rot
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_physical_env
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import load_v1g_actor
from dexgym.tasks.direct.bimanual_hoi_s0 import perception as PM, mdp
from dexgym.tasks.direct.bimanual_hoi_s0.perception import Perception
from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization
from dexgym.tasks.direct.bimanual_hoi_s0.contact_transfer import ContactTransfer
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import MonitoredPenetrationConfig
D = '/DATA/dexgym/wristobs/tmp/m2/c/'; tag, spec = sys.argv[1], json.load(open('/DATA/dexgym/wristobs/tmp/m2/c/'+sys.argv[1]+'.json')); m, GR = spec['m'], spec['groups']; G = len(GR); n = m*G; dev = 'cuda:0'; t00 = time.time()
RUNS = Path('artifacts/cube_new1/runs')
asset, model, reference, starts = open_cube1_scene(Path(os.environ['LIBRARY']), os.environ['CLIP'], None, Path(os.environ['Q'])); L = reference.num_states
# the action scaling and filters of the training (25 mm, 15 deg, low-pass 0.3 / 0.2). Until 2026-12-25 01:45 this tool used the defaults (20 mm, 10 deg, no filter): all its earlier results are with weaker wrists
from dataclasses import asdict
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import v1g_contract as VC
ACTION = VC.action_scales_for_saved_contract(dict(asdict(VC.ACTION_SCALES), action_ema_alpha=.3, wrist_ema_alpha=.2)); print("action", ACTION, flush=True)
env = make_physical_env(model, reference, starts, num_envs=n, device=dev, horizon=L-1, termination_config=MonitoredPenetrationConfig(), action_config=ACTION)
env.reset_rigid = None; env.contact_guidance = lambda *a, **k: None; env.command_delay = 0.; env.arm_calibration = None; env.object_push = None; env.object_kicks = None
r = np.radians; P0, D0 = Perception().config, DomainRandomization().config
pcfg = replace(P0, object_position_sigma_m=.0004, object_rotation_sigma_rad=r(.6), object_position_bias_m=.002, object_rotation_bias_rad=r(1.5), finger_bias_rad=0., finger_offset_rad=0., finger_zero_deg=(-1., 1.), finger_lag_s=(.005, .04), action_mask=None,
               wrist_bias_position_m=.002, wrist_bias_rotation_rad=r(.5), arm_spread=.15, gt_object_delay=(1., 2., 1.), vision=replace(P0.vision, period_steps=(1., 1.), drift_position_m=.0005, drift_rotation_rad=r(.7), loss_probability=0., bad_frame_probability=0., spin_error=(0., 0., 1.5)))
dcfg = replace(D0, finger_friction=(.25, .55), finger_grip=(1., 1., 1.), joint_friction_deg=(.2, 1.), finger_stiffness=(.8, 1.1), mass=.05, damping=.1, block_edges_mm=(-.1, 0., -.2, 0.))
# networks
def load(name):
    run, it = name.rsplit('_', 1)
    if run == 'avg':   # weights averaged over checkpoints, tmp/avg/
        z = np.load(f'/DATA/dexgym/wristobs/tmp/avg/new1_avg_{it}_low.npz'); f = lambda k: torch.as_tensor(z[k], device=dev).float(); return f('norm_mean'), f('norm_std'), [(f(f'w{i}'), f(f'b{i}')) for i in range(4)]
    a, _ = load_v1g_actor(RUNS/f'new1_{run}'/f'checkpoint_{it}.actor.pt'); v = [p.to(dev) for p in a.net.state_dict().values()]
    return a.norm.mean.to(dev).float(), a.norm.std().to(dev).float(), [(v[2*i].float(), v[2*i+1].float()) for i in range(4)]
names = sorted({x for g in GR for _, x in g['nets']}); N = {k: load(k) for k in names}
b = np.load('artifacts/cube_new1/deploy/new1_s_39000_low.npz')
if 's_39000' in N: assert np.allclose(N['s_39000'][0].cpu().numpy(), b['norm_mean']) and np.allclose(N['s_39000'][2][3][0].cpu().numpy(), b['w3']) and np.allclose(N['s_39000'][1].cpu().numpy(), b['norm_std'], rtol=1e-5)
T = L-1+10; W = torch.zeros((len(names), T, G), device=dev)
for gi, g in enumerate(GR):
    w = np.zeros((T, len(names))); w[:, names.index(g['nets'][0][1])] = 1
    for c, x in g['nets'][1:]:
        a = np.clip((np.arange(T)-c+1)/g.get('ramp', 10), 0, 1)[:, None]; e = np.zeros(len(names)); e[names.index(x)] = 1; on = np.arange(T) >= c; w[on] = ((1-a)*w+a*e)[on]
    W[:, :, gi] = torch.as_tensor(w.T, device=dev)
def one(X, o):
    mean, std, Z = X; x = (o-mean)/std
    for i, (w, c) in enumerate(Z):
        x = x@w.T+c
        if i < 3: x = torch.nn.functional.elu(x)
    return torch.tanh(x)
def policy(o, k):
    k = min(k, T-1); out = torch.zeros((n, 52), device=dev); o = o.view(G, m, -1); out = out.view(G, m, 52)
    for i, name in enumerate(names):
        g = torch.nonzero(W[i, k] > 0).flatten()
        if len(g): out[g] += W[i, k, g][:, None, None]*one(N[name], o[g].reshape(len(g)*m, -1)).view(len(g), m, 52)
    return out.view(n, 52)
# the same draws in every group
tiled = {}
for f in ('rand', 'randn', 'randint'):
    real = getattr(torch, f)
    def wrap(*a, _r=real, **k):
        x = _r(*a, **k); return x[:m].repeat(G, *([1]*(x.ndim-1))) if k.get('generator') is env.rng and x.ndim and x.shape[0] == n else x
    setattr(torch, f, wrap)
# the hands as measured
M = json.load(open('scripts/bimanual_hoi_s0/cube1_wristobs/deploy/measured_hand.json')); rng = np.random.default_rng(spec.get('seed', 1)); t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=dev)
opt = lambda g, k, d: g.get(k, spec.get(k, d)); stack = lambda f: t(np.concatenate([f(g) for g in GR]))
u10, u10s, z40, e23, u4, uc = rng.random((m, 10)), rng.random((m, 10)), rng.normal(size=(m, 40)), rng.normal(size=(m, 2, 3)), rng.random((m, 4)), rng.random((m, 4)); ax = rng.normal(size=(m, 2, 3)); ax /= np.linalg.norm(ax, axis=-1, keepdims=True)
kf40 = np.array([max(x, .6) for x in M['friction_deg']]); ADD = np.array([[.6, 4.2, -.2], [-1.6, -.3, -1.5]])*np.array([-1, -1, 1.])   # lab axes -> reference axes (yaw 180)
FR = stack(lambda g: (opt(g, 'mu', [.25, .55])[0]+(opt(g, 'mu', [.25, .55])[1]-opt(g, 'mu', [.25, .55])[0])*u10)/.7); JF = stack(lambda g: np.radians(np.tile(kf40*opt(g, 'kfr', 1.35), (m, 1)))); ST = stack(lambda g: opt(g, 'stiff', [.5, 1.1])[0]+(opt(g, 'stiff', [.5, 1.1])[1]-opt(g, 'stiff', [.5, 1.1])[0])*u10s)
Z = stack(lambda g: np.radians(np.array(M['zero_deg'])*opt(g, 'zmean', 0)+z40*np.minimum(M['zero_sd_deg'], 1.)*opt(g, 'zsd', 1.))); WB = -.001*stack(lambda g: e23*opt(g, 'esd', 1.)+ADD*opt(g, 'add', 1.)+np.array(opt(g, 'more', [[0, 0, 0], [0, 0, 0]])))   # what the arm believes minus where the hand is
from dexgym.tasks.direct.bimanual_hoi_s0 import domain as D_
# spec "hands": npz with one hand per robot (the same m hands in every group): hard (m), closer (m) mm, strength (m,10), mu (m,10), kfr (m), offset (m,2,3) lab mm and turn (m,2,3) deg = hand stands off where the arm believes, zero (m,40) deg, dead (m) controls, lag (m) s
PR = {k: v[:m] for k, v in np.load(D+spec["hands"]).items()} if spec.get("hands") else None
if PR is not None:
    tl = lambda x: t(np.tile(x, (G,)+(1,)*(x.ndim-1))); FR, ST, JF = tl(PR["mu"]/.7), tl(PR["strength"]), tl(np.radians(kf40*PR["kfr"][:, None])); Z = tl(np.radians(PR["zero"])); WB = -.001*tl(PR["offset"]*np.array([-1, -1, 1.]))
EDGE = {}; uh = np.random.default_rng([spec.get('seed', 1), 9]).random((m, 2)); HD = stack(lambda g: opt(g, 'hard', [0, 0])[0]+(opt(g, 'hard', [0, 0])[1]-opt(g, 'hard', [0, 0])[0])*uh[:, 0]); GL = stack(lambda g: opt(g, 'closer', [0, 0])[0]+(opt(g, 'closer', [0, 0])[1]-opt(g, 'closer', [0, 0])[0])*uh[:, 1])
if PR is not None: HD, GL = tl(PR["hard"]), tl(PR["closer"])   # 'hard' [lo, hi]: skin 0 soft to 1 hard; 'closer' [lo, hi] mm per side
dom = DomainRandomization(dcfg); env.domain = dom; dom.gap = 1.; dr0 = dom.reset
def dreset(env_, mask, frames=None):
    dr0(env_, mask, frames); dom.finger_friction, dom.joint_friction, dom.finger_stiffness = FR, JF, ST; dom.factors[:, 0] = FR.mean(-1)
    if D_.SKIN_RANGE is not None: dom.skin_hardness = HD
    if D_.SPRING_SPREAD is not None: dom.spring = torch.zeros((n, 24), device=dev)
    env_.batch.set_domain(dom.factors, **dom.hand())
    if dcfg.glove_mm is not None:   # the block edges of the first reset, plus the closer contact asked for
        if 'e' not in EDGE: EDGE['e'] = torch.rand((m, 2), device=dev, generator=torch.Generator(dev).manual_seed(5)).repeat(G, 1)*torch.tensor([0., 0.], device=dev)+2.*GL[:, None]
        dom.block_edges = EDGE['e']; env_.batch.set_block_edges(dom.block_edges, 2.*dcfg.glove_mm[1])
dom.reset = dreset
q = Perception(pcfg); q.scale = q.arm_scale = 1.; q.set_gap(10, dev); env.perception = q; tr = ContactTransfer(start_translation_m=0., start_rotation_deg=0., start_noise_probability=0., wrist_spread_m_per_side=0.); env.contact_transfer = tr; env.perception.contact_transfer = (tr, env.hand_object_geometry)
q.finger_zero = lambda state: Z
ep0 = q.episode
def episode(state): d = ep0(state); d['wrist_position_bias'] = WB; d.update(wrist_rotation_bias=-TW) if PR is not None and "turn" in PR else None; return d
q.episode = episode
if PR is not None and "dead" in PR:   # the arm as identified on 21 robot runs (armid.py): dead time, then a lag with speed caps, and a constant offset of what is reached
    from collections import deque
    AB = .001*t(np.tile(np.array(spec.get("reach", [[0., 0, 0], [0, 0, 0]]))[None]*np.array([-1, -1, 1.]), (n, 1, 1))); DT_, LG = tl(PR["dead"]), tl(PR["lag"]); TW = tl(np.radians(PR["turn"]*np.array([-1, -1, 1.]))); past = deque(maxlen=9); eye = torch.arange(n, device=dev)
    def sent_wrist(state, w, u, tracking=None):
        u = torch.cat((u[..., :3]-WB+AB, PM._rotated(TW, u[..., 3:])), -1); past.appendleft(u); a = DT_.floor().long().clamp(0, 7); f = (DT_-a)[:, None, None]; h = torch.stack([past[min(i, len(past)-1)] for i in range(9)]); u0, u1 = h[a, eye], h[a+1, eye]; p = u0[..., :3]*(1-f)+u1[..., :3]*f; q1 = torch.where((u0[..., 3:]*u1[..., 3:]).sum(-1, keepdim=True) < 0, -u1[..., 3:], u1[..., 3:]); r_ = u0[..., 3:]*(1-f)+q1*f; r_ = r_/r_.norm(dim=-1, keepdim=True)
        k_ = (.02/LG.clamp_min(.02))[:, None, None]; o = k_*(p-w[..., :3]); o = o*(.0056/o.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp_max(1.); y = k_*mdp.log_so3(mdp.quaternion_product(r_, conj_(w[..., 3:]))); y = y*(.019/y.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp_max(1.); return torch.cat((w[..., :3]+o, PM._rotated(y, w[..., 3:])), -1)
    conj_ = lambda x: x*torch.tensor([-1., -1., -1., 1.], device=dev); q.sent_wrist = sent_wrist
band = torch.full((), r(11.46), device=dev); hc0 = q.hand_command; hold_cmd = {}
def hand_command(state, c): read = env._state.finger_q-Z; x = torch.minimum(torch.maximum(c, read-band), read+band); hold_cmd['load'] = torch.rad2deg(x-read); return hc0(state, x)
q.hand_command = hand_command
# start of the block: spread like the robot runs (0 to 8 mm, 0 to 9 deg) unless given
S = np.concatenate([np.stack([opt(g, 'start', [0, 8, 0, 9])[0]+(opt(g, 'start', [0, 8, 0, 9])[1]-opt(g, 'start', [0, 8, 0, 9])[0])*u4[:, 0], opt(g, 'start', [0, 8, 0, 9])[2]+(opt(g, 'start', [0, 8, 0, 9])[3]-opt(g, 'start', [0, 8, 0, 9])[2])*u4[:, 1]], 1) for g in GR])
o0 = np.asarray(reference.object_pose_ref[0], float); axg = np.tile(ax, (G, 1, 1)); pos = o0[:3]+axg[:, 0]*S[:, :1]/1000; rot = (Rot.from_rotvec(axg[:, 1]*np.radians(S[:, 1:]))*Rot.from_quat(o0[3:])).as_quat(); OBJ0 = t(np.c_[pos, rot])
env._perturbed_object_pose = lambda pose, noise=None, frames=None: OBJ0.to(pose.dtype)
# gaps, swapped ends, stalls
K = {k: np.zeros(n, int) for k in ('gap_at', 'gap_n', 'swap_n', 'stall_at', 'stall_n')}
for gi, g in enumerate(GR):
    s = slice(gi*m, gi*m+m)
    if opt(g, 'gap', None): a, z, l = opt(g, 'gap', None); K['gap_at'][s] = a+(uc[:, 0]*(z-a)).astype(int); K['gap_n'][s] = l; K['swap_n'][s] = opt(g, 'swapfor', 0)
    if opt(g, 'stall', None): a, z, l = opt(g, 'stall', None); K['stall_at'][s] = a+(uc[:, 1]*(z-a)).astype(int); K['stall_n'][s] = l
K = {k: torch.as_tensor(v, device=dev) for k, v in K.items()}; nf0, ciw0 = q.new_frame, q._cube_in_wrists
def new_frame(state, step, params): x = nf0(state, step, params); s = step.to(torch.int64); return x & ~((K['gap_n'] > 0) & (s >= K['gap_at']) & (s < K['gap_at']+K['gap_n']))
q.new_frame = new_frame
flipq = torch.tensor([1., 0., 0., 0.], device=dev)   # half a turn about the block's x axis: the long axis points the other way
def ciw(true_state, state, step, params):
    s = step.to(torch.int64); on = (K['swap_n'] > 0) & (s >= K['gap_at']+K['gap_n']) & (s < K['gap_at']+K['gap_n']+K['swap_n']); x = ciw0(true_state, state, step, params)
    if not bool(on.any()): return x
    y = x.view(n, 2, 7); f = torch.cat((y[..., :3], mdp.quaternion_product(y[..., 3:], flipq.expand(n, 2, 4))), -1); return torch.where(on[:, None], f.flatten(1), x)
q._cube_in_wrists = ciw
if spec.get('bank'):   # robots start from recorded states: spec 'bank' file, 'times' [lo, hi] s, optional 'runs' (indices); every group the same states in the same order
    z = np.load(D+spec['bank']); sel = (z['time'] >= spec['times'][0]-1e-6) & (z['time'] <= spec['times'][1]+1e-6) & np.isin(z['frame'], np.asarray(starts)) & (np.isin(z['run'], spec['runs']) if spec.get('runs') is not None else True)
    ids = np.flatnonzero(sel); PICK = np.tile(ids[np.arange(m) % len(ids)], G); BK = {k: torch.as_tensor(z[k][PICK].astype(np.float32 if k != 'frame' else np.int64), device=dev) for k in ('frame', 'q', 'qd', 'wrist', 'wrist_twist', 'obj', 'obj_twist')}
    env._bank_states = lambda frames, fields: (BK['frame'], [BK[k] for k in ('q', 'qd', 'wrist', 'wrist_twist', 'obj', 'obj_twist')]); env.reset_bank, env.reset_bank_probability = {}, 1.; print(len(ids), 'states used of', len(z['frame']), 'in runs', np.unique(z['run'][ids]).tolist())
torch.manual_seed(1); env.rng.manual_seed(int(spec.get('seed', 1))); env.reset(torch.zeros(n, dtype=torch.long, device=dev)); START = env.progress.cursor.clone(); print('start frames', int(START.min()), int(START.max()))
print('ready', round(time.time()-t00), 's', n, 'robots', G, 'groups', flush=True); t0 = time.time()
Wm = torch.as_tensor(b['world_from_reference'][:3, :3].astype(np.float32), device=dev); oref, wref = t(reference.object_pose_ref), t(reference.wrist_pose_ref)
conj = lambda x: x*torch.tensor([-1., -1., -1., 1.], device=dev); alive = torch.ones(n, dtype=torch.bool, device=dev); good = alive.clone() & False; at = torch.full((n,), -1, device=dev); kind = torch.zeros(n, dtype=torch.long, device=dev); rec = []
OBS = []; OK_ = spec.get("obs_at", []); UN = min(T, spec.get('until', T)); has_stall = bool((K['stall_n'] > 0).any())
for k in range(UN):
    if has_stall:
        for j in range(int(K['stall_n'].max())):
            on = (K['stall_n'] > j) & (K['stall_at'] == k)
            if bool(on.any()) and getattr(env, 'sent_command', None) is not None:
                qp, qv, ws = env.batch.qpos.clone(), env.batch.qvel.clone(), env.batch._previous_wrist.clone(); env.batch.step(env.sent_command)
                for x, y in ((env.batch.qpos, qp), (env.batch.qvel, qv), (env.batch._previous_wrist, ws)): x.copy_(torch.where(on.view(-1, *[1]*(x.ndim-1)), x, y))
                env.batch.mjw.kinematics(env.batch._model, env.batch.data); env._state = env.batch.state()
    ob_ = env._observation(); OBS.append(ob_.half().cpu().numpy()) if k in OK_ else None; s = env.step(policy(ob_, k)); deg = torch.rad2deg(s.error[1]); mm = 1000*s.error[0]; done = alive & s.transition.done; fail = alive & s.transition.failure
    at = torch.where(fail, k, at); kind = torch.where(fail, torch.where(s.dropped, 1, torch.where(s.action.command_infeasible, 2, 3)), kind); good |= done & ~fail & (deg <= 30) & (mm < 60)
    if spec.get("arm_debug") and k in (5,10,20,30,40,50,59):
        g_=s.transition.progress.cursor.long(); v_=lambda p: (1000*(p-wref[g_,:,:3])@Wm.T)[:m].median(0).values.cpu().numpy().round(1).tolist(); h_=s.transition.history.previous_command if hasattr(s.transition,"history") else env.history.previous_command
        A_=s.transition.history.actions[:, 0] if hasattr(s.transition,"history") and hasattr(s.transition.history,"actions") else None; bw=t(b["wrist_ref"]); print("REF bundle minus env, mm",(1000*(bw[g_[0],:,:3]-wref[g_[0],:,:3])@Wm.T).cpu().numpy().round(2).tolist(),"max over clip",float((1000*(bw[:,:,:3]-wref[:,:,:3])).norm(dim=-1).max()),"goal",int(g_[0]),"history",[x for x in dir(env.history) if not x.startswith("_")][:12],flush=True)
        P_=env.history.previous_action[:m]; R_=mdp.rotate(wref[g_[:m],1,3:].float(), .025*P_[:,43:46]) if hasattr(mdp,"rotate") else None; print("DEC",k,"raw",(policy(ob_,k)[:m,43:46]).median(0).values.cpu().numpy().round(3).tolist(),"ema",P_[:,43:46].median(0).values.cpu().numpy().round(3).tolist(),"ema in lab mm",(1000*R_@Wm.T).median(0).values.cpu().numpy().round(1).tolist() if R_ is not None else None,"issued-ref lab",v_(env.history.previous_command.wrist_pose[...,:3]),flush=True)
        print("ARM",k,"issued",v_(h_.wrist_pose[...,:3]),"sent to the simulated wrist + WB",v_(env.sent_command.wrist_pose[...,:3]+WB),"reached + WB",v_(s.state.wrist_pose[...,:3]+WB),flush=True)
    if k % 5 == 0:   # state after control k: goal frame max(k+1-10,0)
        g = s.transition.progress.cursor.long(); st = s.state; e = mdp.log_so3(mdp.quaternion_product(conj(oref[g, 3:]), st.object_pose[:, 3:])); lw = st.wrist_pose+0; lw = torch.cat((lw[..., :3]+WB, lw[..., 3:]), -1)
        rec.append(torch.cat((torch.rad2deg(e), 1000*(st.object_pose[:, :3]-oref[g, :3])@Wm.T, (1000*(lw[..., :3]-wref[g, :, :3])@Wm.T).flatten(1), torch.where(alive, 1., 0.)[:, None], hold_cmd['load']), -1).half())
    alive = alive & ~done
    if not bool(alive.any()): break
rec = torch.stack(rec, 1).cpu().numpy().astype(np.float32); good, at, kind = good.cpu().numpy(), at.cpu().numpy(), kind.cpu().numpy(); surv = alive.cpu().numpy()
np.savez(D+tag+'.npz', obs=np.stack(OBS, 1) if OBS else np.zeros(1), obs_k=np.array(OK_), start=START.cpu().numpy(), pick=(PICK if spec.get('bank') else np.zeros(1)), rec=rec, good=good, at=at, kind=kind, alive=surv, names=[g['name'] for g in GR], m=m, spec=json.dumps(spec))
for gi, g in enumerate(GR):
    s = slice(gi*m, gi*m+m); a = at[s]/50; x = good[s] if UN == T else surv[s]; print('%-34s %4d /%4d  %5.1f %% | lost <4.6 %3d 4.6-5.8 %3d 5.8-8.6 %3d 8.6-10.6 %3d later %3d | finger stop/drop %d' % (g['name'], x.sum(), m, 100*x.mean(), ((a >= 0) & (a < 4.6)).sum(), ((a >= 4.6) & (a < 5.8)).sum(), ((a >= 5.8) & (a < 8.6)).sum(), ((a >= 8.6) & (a < 10.6)).sum(), (a >= 10.6).sum(), (kind[s] == 1).sum()), flush=True)
print('flight', round(time.time()-t0), 's', flush=True)
