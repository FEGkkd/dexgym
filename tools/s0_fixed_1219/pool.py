"""Asynchronous rollout pool: W CPU worker processes x K native envs each; the main process runs the Student batched on
the GPU. Workers compute the gt16 label (CPU, exact eval path) from the zero-latency 817-d ground-truth observation,
execute teacher or student (per-step Bernoulli beta), apply kicks/perturbations, record frames and snapshots.

Job (dict): id, frame, pose|None, rigid (deg,mm)|None, hold, domain (4)|None, kick_rate (p,lin,ang)|None,
kicks [{step,linear_m_s,angular_rad_s}] (gt_suite convention), snapdata (stash, warm rows)|None, max_steps, beta,
seed, truncate (bool), record (bool), bank (save teacher snapshots every BANK_EVERY controls), rigid_exact
[deg, axis xyz], mode (main side only: live|freeze_cur|replay_cur|freeze_tgt|freeze_center).
A snapshot restart first feeds its K recorded preceding frames ("warm" rows: not executed, not in the loss) to the
Student GRU, then runs closed loop from the snapshot.
"""
import multiprocessing as mp
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N_HAND = 768
ONSET_DEG, ONSET_RUN = 15., 10
# truncation (rotation deg / position mm held TRUNC_RUN controls); S1_TRUNC_DEG / S1_TRUNC_MM override from round 2
TRUNC_DEG = float(os.environ.get('S1_TRUNC_DEG', 35.))
TRUNC_MM = float(os.environ.get('S1_TRUNC_MM', 25.))
TRUNC_RUN = 10
SNAP_EVERY = 5
BANK_EVERY = 40
HIST = 48


# ----------------------------------------------------------------------------------------------- worker side
class Slot:
    def __init__(self):
        self.envs = {}
        self.job = None


def _env_for(slot, hold):
    import simcore as sc
    import gt_suite as gs
    if hold not in slot.envs:
        if hold == 0:
            slot.envs[hold] = sc.make_env()
        else:
            asset, model, ref, starts = sc.scene()
            import copy
            href = gs.held_reference(ref, hold)
            env = gs._make_env(copy.deepcopy(model), href, np.asarray([0], dtype=np.int64), 'cpu',
                               href.control_intervals, reward_config=gs.REWARD_CONFIG, action_config=sc.init()['action'])
            env.perception.scale = 0.
            slot.envs[hold] = env
    return slot.envs[hold]


def _reset(slot, job):
    import torch
    import simcore as sc
    from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization
    from dexgym.tasks.direct.bimanual_hoi_s0.mdp import reset_history, reset_progress
    hold = int(job.get('hold', 0))
    env = _env_for(slot, hold)
    dom = list(job.get('domain') or (1., 1., 1., 1.))
    dom[0] *= .22 / .7
    env.domain = DomainRandomization(fixed=dom)
    env.rng.manual_seed(int(job.get('seed', 20261217)))
    frame = int(job.get('frame', 0))
    mask = torch.ones(1, dtype=torch.bool)
    index = torch.tensor([frame], dtype=torch.long)
    # gt_suite builds each case with horizon = remaining controls; the horizon only filters RSI starts (+ timeout flag)
    snap = job.get('snapdata')
    env.set_curriculum(max(1, env.reference.control_intervals - (0 if snap is not None else frame)), 1.)
    slot.warm = []
    if snap is not None:
        sc.initialize_case(env, 0, None)  # applies the domain to the model
        sc.restore(env, snap[0])
        slot.warm = list(snap[1])
        env.rng.manual_seed(int(job.get('seed', 20261217)))
        obs = env._observation()
    else:
        obs = None
        if job.get('rigid') is None and job.get('rigid_exact') is None and not job.get('rest'):
            try:
                obs = sc.initialize_case(env, frame, None if job.get('pose') is None else np.asarray(job['pose']))
            except ValueError:  # qualification check (start list / 2 mm depth): use the direct reset below
                if job.get('kind') is None:
                    raise
    if obs is None:
        f = env.ref
        fields = [f[k][index].clone() for k in ('q_ref', 'qd_ref', 'wrist_pose_ref', 'wrist_twist_ref',
                                                 'object_pose_ref', 'object_twist_ref')]
        if job.get('pose') is not None:
            fields[4] = torch.as_tensor(job['pose'], dtype=torch.float32)[None]
        if job.get('rigid') is not None:
            deg, mm = job['rigid']
            env.reset_rigid = (float(deg), float(mm), 1., -1, 10 ** 6)
            fields = env._rigid_excursion(fields, index)
            env.reset_rigid = None
        if job.get('rigid_exact') is not None:
            fields = _rigid_exact(fields, *job['rigid_exact'])
        if job.get('rest'):
            for k in (1, 3, 5):
                fields[k] = torch.zeros_like(fields[k])
        env.domain.reset(env, mask)
        env.batch.reset(mask, *fields)
        env._state = env.batch.state()
        env.progress = reset_progress(index)
        env.history = reset_history(env._state)
        seeds = torch.randint(1 << 24, (1,), generator=env.rng)
        env.perception_state = env.perception.reset(None, mask, seeds, env._state)
        obs = env._observation()
    if job.get('kick0') is not None:
        obs = sc.kick(env, *job['kick0'])
    slot.env, slot.obs, slot.k = env, obs, 0
    slot.rng = np.random.default_rng(int(job.get('seed', 0)) + 7)
    slot.rows = []
    slot.ring = []
    slot.run15 = slot.runbad = 0
    slot.onset = None
    slot.saved = []
    slot.controls = (env.reference.control_intervals - frame) if snap is None else None
    slot.warm_sent = False
    slot.kicks = {int(k['step']): k for k in job.get('kicks', ())}
    slot.job = job


def _rigid_exact(fields, deg, ax, ay, az):
    """Both wrists and the cube turned rigidly by exactly deg about a fixed axis through the cube centre."""
    import torch
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_rotvec(np.radians(deg) * np.asarray([ax, ay, az]) / np.linalg.norm([ax, ay, az]))
    R = torch.as_tensor(rot.as_matrix(), dtype=torch.float32)
    wrist, cube = fields[2].clone(), fields[4].clone()
    c = cube[:, :3]
    cube[:, 3:] = torch.as_tensor((rot * Rotation.from_quat(cube[0, 3:].numpy())).as_quat(), dtype=torch.float32)[None]
    for h in range(wrist.shape[1]):
        wrist[:, h, :3] = (wrist[:, h, :3] - c) @ R.T + c
        wrist[:, h, 3:] = torch.as_tensor((rot * Rotation.from_quat(wrist[0, h, 3:].numpy())).as_quat(),
                                          dtype=torch.float32)[None]
    fields = list(fields)
    fields[2], fields[4] = wrist, cube
    # rotate the reference velocities with the grasp (linear and angular parts)
    wt, ot = fields[3].clone(), fields[5].clone()
    wt[..., :3], wt[..., 3:] = wt[..., :3] @ R.T, wt[..., 3:] @ R.T
    ot[..., :3], ot[..., 3:] = ot[..., :3] @ R.T, ot[..., 3:] @ R.T
    fields[3], fields[5] = wt, ot
    return fields


def _payload(slot, net, geo):
    import torch
    import simcore as sc
    with torch.inference_mode():
        x = net.simulation_input(slot.obs)
        slot.a_t = net(x)[0].numpy().copy()
    slot.x817 = x[0].numpy().astype(np.float32)
    slot.geo = geo(slot.env)
    slot.objp = slot.env._state.object_pose[0].numpy().astype(np.float32)
    slot.goalp = sc.goal_pose(slot.env)
    slot.cursor = int(slot.env.progress.cursor[0])
    out = dict(job=slot.job['id'], k=slot.k, x=slot.x817[sc.KEEP], geo=slot.geo, obj=slot.objp, goal=slot.goalp)
    if slot.k == 0 and slot.warm and not slot.warm_sent:
        out['warm'] = dict(x=np.stack([r[0][sc.KEEP] for r in slot.warm]), geo=np.stack([r[4] for r in slot.warm]),
                           obj=np.stack([r[5] for r in slot.warm]), goal=np.stack([r[6] for r in slot.warm]))
        slot.warm_sent = True
    return out


def _history(slot, k):
    """Up to HIST recorded frames preceding live step k (this segment's warm rows first)."""
    hist = slot.warm + slot.rows[:k]
    return hist[-HIST:]


def _step(slot, a_s, snaps_out):
    """Execute one control. Returns None while running, else the segment summary."""
    import torch
    import simcore as sc
    job, env = slot.job, slot.env
    beta = float(job.get('beta', 1.))
    teacher = beta >= 1. or (beta > 0 and slot.rng.random() < beta)
    a = slot.a_t if teacher or a_s is None else a_s
    if slot.k % SNAP_EVERY == 0 and job.get('truncate'):
        slot.ring.append((slot.k, sc.stash(env)))
        slot.ring = slot.ring[-14:]
    if job.get('bank') and slot.k % BANK_EVERY == 0 and slot.k >= 16:
        key = (job['id'], slot.k)
        snaps_out[key] = (sc.stash(env), _history(slot, slot.k))
        slot.saved.append(dict(key=list(key), kind='bank', cursor=int(env.progress.cursor[0]),
                               domain=job.get('domain'), hold=job.get('hold', 0)))
    reason = None
    try:
        with torch.inference_mode():
            step = env.step(torch.from_numpy(np.asarray(a, dtype=np.float32)[None]), auto_reset=False)
    except sc.CommandInfeasible:
        step, reason = None, 'command'
    if step is not None:
        c, pe, re = sc.errors(step, env)
        if job.get('record'):
            slot.rows.append((slot.x817, slot.a_t, np.zeros(52, np.float32) if a_s is None else a_s, teacher,
                              slot.geo, slot.objp, slot.goalp, slot.cursor, c, pe, re))
        else:
            slot.rows.append((None, None, None, teacher, None, None, None, slot.cursor, c, pe, re))
        slot.k += 1
        slot.obs = step.observation
        if bool(step.transition.failure[0]):
            reason = 'dropped' if bool(step.dropped[0]) else 'tracking'
        # failure onset: first of ONSET_RUN consecutive controls with rotation error > 15 deg
        slot.run15 = slot.run15 + 1 if re > ONSET_DEG else 0
        if slot.run15 == ONSET_RUN and slot.onset is None:
            slot.onset = slot.k - ONSET_RUN
            if job.get('truncate') and job.get('beta', 1.) < 1:
                for back in (20, 35, 50):
                    want = slot.onset - back
                    cand = [(kk, s) for kk, s in slot.ring if kk <= want]
                    if want >= 0 and cand:
                        kk, s = cand[-1]
                        key = (job['id'], kk)
                        snaps_out[key] = (s, _history(slot, kk))
                        slot.saved.append(dict(key=list(key), kind='fail', back=back, onset=slot.onset,
                                               domain=job.get('domain'), hold=job.get('hold', 0)))
        slot.runbad = slot.runbad + 1 if (re > TRUNC_DEG or pe > TRUNC_MM) else 0
        if reason is None and job.get('truncate') and slot.runbad >= TRUNC_RUN:
            reason = 'truncate'
        if reason is None and job.get('kick_rate') is not None:
            p, lin, ang = job['kick_rate']
            if slot.rng.random() < p:
                v, w = slot.rng.normal(size=(2, 3))
                slot.obs = sc.kick(env, v / np.linalg.norm(v) * slot.rng.uniform(0, lin),
                                   w / np.linalg.norm(w) * slot.rng.uniform(0, ang))
        kk = slot.kicks.get(int(job.get('frame', 0)) + slot.k)
        if reason is None and kk is not None:
            slot.obs = sc.kick(env, kk['linear_m_s'], kk['angular_rad_s'])
        if reason is None and bool(step.transition.reference_end[0]):
            reason = 'end'
        if reason is None and slot.k >= int(job.get('max_steps', 10 ** 9)):
            reason = 'cap'
        if reason is None and slot.controls is not None and slot.k >= slot.controls + sc.START_HOLD:
            reason = 'end'
    if reason is None:
        return None
    return reason


def _finish(slot, reason, store):
    import simcore as sc
    job = slot.job
    r = slot.rows
    cur = np.array([x[8] for x in r], np.int64) if r else np.zeros(0, np.int64)
    pe = np.array([x[9] for x in r], np.float32) if r else np.zeros(0, np.float32)
    re = np.array([x[10] for x in r], np.float32) if r else np.zeros(0, np.float32)
    hold = int(job.get('hold', 0))
    ok = (pe <= 10) & (re <= 15)
    counted = (cur - hold) >= 0
    complete = reason == 'end' and slot.controls is not None and slot.k == slot.controls + sc.START_HOLD
    if job.get('snapdata') is not None:
        complete = reason == 'end'
    summ = dict(id=job['id'], kind=job.get('kind'), group=job.get('group'), frame=int(job.get('frame', 0)),
                steps=int(slot.k), reason=reason, complete=bool(complete),
                final_ok=bool(len(ok) and ok[-1]), ok=int((ok & counted).sum()),
                end_frame=int(cur[-1] - hold) if len(cur) else int(job.get('frame', 0)),
                pos_rms=float(np.sqrt((pe ** 2).mean())) if len(pe) else None,
                rot_rms=float(np.sqrt((re ** 2).mean())) if len(re) else None,
                onset=slot.onset, teacher_frac=float(np.mean([x[3] for x in r])) if r else None,
                saved=slot.saved, mode=job.get('mode', 'live'), beta=job.get('beta', 1.))
    if job.get('trace'):
        summ['trace'] = dict(cursor=cur.tolist(), pos=pe.round(2).tolist(), rot=re.round(2).tolist())
    if job.get('record') and r:
        nw = len(slot.warm)
        r = slot.warm + r
        store.append(dict(job=np.full(len(r), job['id'], np.int32), k=np.arange(len(r), dtype=np.int32) - nw,
                          warm=np.arange(len(r)) < nw,
                          obs=np.stack([x[0] for x in r]), a_t=np.stack([x[1] for x in r]),
                          a_s=np.stack([x[2] for x in r]), teacher=np.array([x[3] for x in r]),
                          geo=np.stack([x[4] for x in r]), obj=np.stack([x[5] for x in r]),
                          goal=np.stack([x[6] for x in r]), cursor_in=np.array([x[7] for x in r], np.int16),
                          cursor=np.array([x[8] for x in r], np.int16),
                          pos_err=np.array([x[9] for x in r], np.float32), rot_err=np.array([x[10] for x in r], np.float32)))
    slot.job = None
    return summ


def worker(w, K, conn, env_vars):
    os.environ.update(env_vars)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(HERE))
    try:
        import torch
        torch.set_num_threads(1)
        import simcore as sc
        net = sc.teacher()
        slots = [Slot() for _ in range(K)]
        geo = None
        snaps_out, store, done = {}, [], []
        conn.send(('ready', w))
        while True:
            msg = conn.recv()
            if msg[0] == 'stop':
                break
            if msg[0] == 'flush':
                path = msg[1]
                n = 0
                if path:
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
                if store and path:
                    data = {k: np.concatenate([s[k] for s in store]) for k in store[0]}
                    n = len(data['k'])
                    np.savez(path + f'.w{w:02d}.npz', **data)
                if snaps_out and path:
                    with open(path + f'.w{w:02d}.snaps.pkl', 'wb') as fp:
                        pickle.dump(snaps_out, fp, protocol=5)
                conn.send(('flushed', n, len(snaps_out)))
                store, snaps_out = [], {}
                continue
            _, acts, jobs = msg
            t0 = time.time()
            for s, slot in enumerate(slots):
                if slot.job is not None and s in acts:
                    reason = _step(slot, acts[s], snaps_out)
                    if reason is not None:
                        done.append(_finish(slot, reason, store))
            for s, job in jobs.items():
                _reset(slots[s], job)
                if geo is None:
                    geo = sc.HandGeoms(slots[s].env)
            out = {}
            for s, slot in enumerate(slots):
                if slot.job is not None:
                    out[s] = _payload(slot, net, geo)
            free = [s for s, slot in enumerate(slots) if slot.job is None]
            conn.send(('tick', out, free, done, time.time() - t0))
            done = []
    except Exception:
        conn.send(('error', traceback.format_exc()))


# ------------------------------------------------------------------------------------------------- main side
class Pool:
    def __init__(self, workers=28, K=8, env_vars=None):
        ctx = mp.get_context('spawn')
        self.W, self.K = workers, K
        env_vars = dict(env_vars or os.environ)
        self.conns, self.procs = [], []
        for w in range(workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=worker, args=(w, K, b, env_vars), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        for c in self.conns:
            m = c.recv()
            if m[0] == 'error':
                raise RuntimeError(m[1])

    def _recv(self, c):
        m = c.recv()
        if m[0] == 'error':
            raise RuntimeError(m[1])
        return m

    def flush(self, path):
        for c in self.conns:
            c.send(('flush', str(path) if path else ''))
        return [self._recv(c)[1:] for c in self.conns]

    def close(self):
        for c in self.conns:
            try:
                c.send(('stop',))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=10)

    def run(self, jobs, policy=None, log=None, every=30.):
        """Asynchronous: whichever workers have reported are served together (natural micro-batching), so slow
        cores never stall fast ones. policy(entries) -> {(w,s): action}; None -> teacher executes."""
        from multiprocessing.connection import wait
        queue = list(jobs)[::-1]
        results, frames = [], 0
        t0 = last = time.time()
        busy = [0.] * self.W
        index = {id(c): w for w, c in enumerate(self.conns)}
        pending = set()
        # spread a short job list over all workers (a worker steps its slots one after another)
        per = max(1, min(self.K, -(-len(queue) // self.W)))
        for w, c in enumerate(self.conns):
            assign = {s: queue.pop() for s in range(per) if queue}
            if assign:
                c.send(('tick', {}, assign))
                pending.add(w)
        active = {w: 0 for w in range(self.W)}
        batches = 0
        while pending:
            ready = wait([self.conns[w] for w in pending])
            got = []
            for c in ready:
                w = index[id(c)]
                _, out, fr, done, sec = self._recv(c)
                busy[w] += sec
                results += done
                active[w] = len(out)
                got.append((w, out, fr))
            entries = [((w, s), p) for w, out, _ in got for s, p in out.items()]
            frames += len(entries)
            acts = {}
            if entries and policy is not None:
                acts = policy(entries)
                batches += 1
            for w, out, fr in got:
                assign = {s: queue.pop() for s in fr if queue}
                a = {s: acts.get((w, s)) for s in out}
                if out or assign:
                    self.conns[w].send(('tick', a, assign))
                else:
                    pending.discard(w)
            if log and time.time() - last > every:
                last = time.time()
                el = last - t0
                log(f'  {len(results)}/{len(results) + sum(active.values()) + len(queue)} segs, {frames} frames, '
                    f'{frames / el:.0f} fps, worker busy {np.mean(busy) / el:.0%}, '
                    f'mean batch {frames / max(1, batches):.0f}')
        return results, frames, time.time() - t0


class StudentRunner:
    """Batched single-step Student inference with per-slot GRU state, snapshot warm-up and E3 switches:
    live | freeze_cur (current cloud content frozen at the first frame, centre live) | replay_cur (current cloud =
    teacher nominal sequence at the same step, centre live) | freeze_tgt (target cloud content frozen at the first
    frame in world coordinates, centre live) | freeze_center (voxel centre of both grids frozen at the first-frame
    goal position, both contents live)."""

    def __init__(self, model, slots, device='cuda', replay=None, jobs=None):
        import torch
        self.torch = torch
        self.m = model.eval()
        self.h = torch.zeros(1, slots, model.hidden, device=device)
        self.dev = device
        self.first = {}
        self.replay = replay  # dict(geo=(T,54,12), obj=(T,7)) cuda tensors: teacher nominal for replay_cur
        self.mode = {} if jobs is None else {j['id']: j.get('mode', 'live') for j in jobs}
        self.warmups = 0
        self._extc = {}

    def _ext(self, mode):
        """'ext:tx,ty,tz,rx,ry,rz,ox,oy,oz' (m, rotation vector in deg, rotation centre in m) -> R, t, o."""
        if mode not in self._extc:
            from scipy.spatial.transform import Rotation
            v = [float(a) for a in mode[4:].split(',')]
            R = Rotation.from_rotvec(np.radians(v[3:6])).as_matrix()
            T = lambda a: self.torch.as_tensor(np.asarray(a), dtype=self.torch.float32, device=self.dev)
            self._extc[mode] = (T(R), T(v[:3]), T(v[6:9]))
        return self._extc[mode]

    def __call__(self, entries, K):
        torch = self.torch
        dev = self.dev
        idx = torch.tensor([w * K + s for (w, s), _ in entries], device=dev)
        P = [p for _, p in entries]
        T = lambda key, src=P: torch.from_numpy(np.stack([p[key] for p in src])).to(dev)
        x, geo, obj, goal = T('x'), T('geo'), T('obj'), T('goal')
        new = torch.tensor([p['k'] == 0 for p in P], device=dev)
        self.h[:, idx[new]] = 0.
        with torch.inference_mode():
            for i, p in enumerate(P):
                if 'warm' in p:  # snapshot restart: run the recorded preceding frames through the GRU, no actions
                    wm = {k: torch.from_numpy(v).to(dev)[None] for k, v in p['warm'].items()}
                    _, h = self.m(wm['x'], wm['geo'], wm['obj'], wm['goal'])
                    self.h[:, idx[i]] = h[:, 0]
                    self.warmups += 1
            pc = self.m.template.current(geo, obj)
            tg = self.m.template.target(goal)
            centre = goal[:, :3].clone()
            for i, ((w, s), p) in enumerate(entries):
                mode = self.mode.get(p['job'], 'live')
                if mode == 'live':
                    continue
                key = (w, s)
                if p['k'] == 0:
                    self.first[key] = (pc[i].clone(), tg[i].clone(), centre[i].clone(), goal[i].clone())
                if mode == 'freeze_cur':
                    pc[i] = self.first[key][0]
                elif mode == 'replay_cur':
                    t = min(p['k'], len(self.replay['obj']) - 1)
                    pc[i] = self.m.template.current(self.replay['geo'][t:t + 1], self.replay['obj'][t:t + 1])[0]
                elif mode == 'freeze_tgt':
                    tg[i] = self.first[key][1]
                elif mode == 'freeze_center':
                    centre[i] = self.first[key][2]
                elif mode in ('blind', 'blind_cur'):  # supplementary (not in PLAN): empty grid(s) -> all-zero voxels
                    pc[i, :, :3] = 1e3
                    if mode == 'blind':
                        tg[i, :, :3] = 1e3
                elif mode in ('freeze_tgt_pos', 'freeze_tgt_rot'):  # R_goal(t) P + p_goal(0) | R_goal(0) P + p_goal(t)
                    g = goal[i].clone()
                    if mode == 'freeze_tgt_pos':
                        g[:3] = self.first[key][3][:3]
                    else:
                        g[3:] = self.first[key][3][3:]
                    tg[i] = self.m.template.target(g[None])[0]
                elif mode == 'freeze_obj':  # fixed_workspace M3: object points frozen at the first frame, hands live
                    pc[i, N_HAND:] = self.first[key][0][N_HAND:]
                elif mode == 'replay_obj':  # object points from the teacher nominal sequence, hands live
                    t = min(p['k'], len(self.replay['obj']) - 1)
                    pc[i, N_HAND:] = self.m.template.current(self.replay['geo'][t:t + 1],
                                                             self.replay['obj'][t:t + 1])[0, N_HAND:]
                elif mode.startswith('ext:'):  # fixed whole-current-cloud extrinsic error p' = o + dR (p - o) + dt
                    R, t, o = self._ext(mode)
                    pc[i, :, :3] = (pc[i, :, :3] - o) @ R.T + o + t
                else:
                    raise ValueError(mode)
            a, h = self.m(x[:, None], geo[:, None], obj[:, None], goal[:, None], self.h[:, idx].contiguous(),
                          cur_override=pc[:, None], tgt_override=tg[:, None], center=centre[:, None])
            self.h[:, idx] = h.float()
        a = a[:, 0].float().cpu().numpy()
        return {key: a[i] for i, (key, _) in enumerate(entries)}
