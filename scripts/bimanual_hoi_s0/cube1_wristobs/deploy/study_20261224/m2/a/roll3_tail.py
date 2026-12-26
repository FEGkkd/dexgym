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
