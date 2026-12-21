"""DAgger collection on N GPU worlds (Warp sim_batch), same job semantics and the same shard format as pool.py.

Every job start is built by the CPU harness's own reset code (pool._reset on a native world: perturbed pose, rigid
excursion, domain, arm seed, kick0, or a CPU snapshot) and moved into a GPU world as a snapshot row; GPU snapshots
(failure restarts taken here) go back in directly. Per control: Teacher label from the zero-latency 817-d
observation, batched Student with per-world GRU state (snapshot restarts warm the GRU on their recorded preceding
frames first), per-world Bernoulli(beta) execution, gt16 kick rate, onset detection with failure snapshots 20/35/50
controls before onset, truncation after 10 controls beyond 35 deg or 25 mm. Start-hold jobs (hold > 0, another
reference) are not taken here: the caller runs them on the CPU pool.

usage: ./run.sh gpu_collect.py JOBS.pkl STUDENT.pt OUT_PREFIX N [seed]
writes OUT_PREFIX.g00.npz, OUT_PREFIX.g00.snaps.pkl, OUT_PREFIX.g00.results.json"""
import json
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

RING = 14


def main():
    import numpy as np
    import torch
    import simcore as sc
    import gpusim as gsim
    import pool as P
    from model import load_student
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    jobs_path, student_path, prefix, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    with open(jobs_path, 'rb') as fp:
        jobs = pickle.load(fp)
    assert all(int(j.get('hold', 0)) == 0 for j in jobs)
    log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
    dev = torch.device('cuda:0')
    net = sc.teacher().to(dev)
    st, ck = load_student(student_path, dev)
    env = gsim.build(N)
    ids = gsim.hand_geom_ids(env)
    ref = torch.as_tensor(np.array(env.reference.object_pose_ref), device=dev, dtype=torch.float32)
    keep = torch.as_tensor(sc.KEEP, device=dev)
    cols = env.batch._object_qvel
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    slot = P.Slot()

    # ---- per-world bookkeeping
    Z = lambda dt=torch.long, v=0: torch.full((N,), v, dtype=dt, device=dev)
    jix = Z(v=-1)          # job index, -1 idle
    k = Z()
    beta = Z(torch.float32)
    trunc = Z(torch.bool)
    rec = Z(torch.bool)
    maxs = Z(v=10 ** 9)
    ctrl = Z(v=-1)         # fresh jobs: controls (end at controls + START_HOLD); snapshot jobs: -1
    kp = Z(torch.float32)
    kl = Z(torch.float32)
    ka = Z(torch.float32)
    run15 = Z()
    runbad = Z()
    onset = Z(v=-1)
    nok = Z()
    nteach = Z()
    pos2 = Z(torch.float32)
    rot2 = Z(torch.float32)
    lastok = Z(torch.bool)
    endc = Z()
    h = torch.zeros(1, N, st.hidden, device=dev)
    domain = torch.ones(N, 4, device=dev)
    saved = [[] for _ in range(N)]
    warm_rows = {}         # job id -> list of recorded preceding rows (11-tuples)
    ring = []              # (k (N,), job index (N,), take() of all worlds)
    queue = list(range(len(jobs)))[::-1]
    results, snaps_out = [], {}
    chunks = []
    frames = 0
    t0 = last = time.time()
    first = True
    nsteps = 0

    def start(worlds):
        """Reset `worlds` (list) to the next queued jobs. Returns the list of (world, job index) started."""
        nonlocal first
        rows, idx, started = [], [], []
        for w in worlds:
            if not queue:
                break
            q = queue.pop()
            job = jobs[q]
            snap = job.get('snapdata')
            if snap is not None and isinstance(snap[0], tuple) and snap[0][0] == 'gpu':
                r = snap[0][1]
                warm = list(snap[1])
                if job.get('kick0') is not None:
                    raise ValueError('kick0 on a GPU snapshot is not used by dagger_jobs')
            else:
                P._reset(slot, job)
                r = gsim.from_cpu(sc.stash(slot.env))
                warm = list(slot.warm)
            dom = list(job.get('domain') or (1., 1., 1., 1.))
            dom[0] *= .22 / .7
            domain[w] = torch.tensor(dom, device=dev)
            rows.append(r)
            idx.append(w)
            warm_rows[job['id']] = warm
            started.append((w, q))
            jix[w] = q
            k[w] = 0
            beta[w] = float(job.get('beta', 1.))
            trunc[w] = bool(job.get('truncate'))
            rec[w] = bool(job.get('record'))
            maxs[w] = int(job.get('max_steps', 10 ** 9))
            ctrl[w] = (env.reference.control_intervals - int(job.get('frame', 0))) if snap is None else -1
            p_, l_, a_ = job.get('kick_rate') or (0., 0., 0.)
            kp[w], kl[w], ka[w] = p_, l_, a_
            saved[w] = []
        if idx:
            it = torch.as_tensor(idx, device=dev)
            for t in (run15, runbad, nok, nteach, endc):
                t[it] = 0
            onset[it] = -1
            pos2[it] = 0.
            rot2[it] = 0.
            lastok[it] = False
            h[:, it] = 0.
            gsim.restore(env, idx, rows, domain=domain)
            first = False
        return started

    def warmup(started):
        """GRU warm-up on recorded preceding frames (not executed, not in the loss), grouped by length."""
        by = {}
        for w, q in started:
            wr = warm_rows[jobs[q]['id']]
            if wr:
                by.setdefault(len(wr), []).append((w, wr))
        with torch.inference_mode():
            for L, grp in by.items():
                T = lambda i: torch.as_tensor(np.stack([np.stack([r[i] for r in wr]) for _, wr in grp]), device=dev)
                x = T(0)[..., keep] if T(0).shape[-1] == 817 else T(0)
                _, hh = st(x.float(), T(4).float(), T(5).float(), T(6).float())
                h[:, torch.as_tensor([w for w, _ in grp], device=dev)] = hh.float()

    def finish(w, reason, iv, fv):
        q, kk, n_ok, n_t, e_c, on, l_ok, c_ = (int(x) for x in iv)
        job = jobs[q]
        complete = (reason == 'end' and c_ >= 0 and kk == c_ + sc.START_HOLD) or \
                   (reason == 'end' and job.get('snapdata') is not None)
        results.append(dict(
            id=job['id'], kind=job.get('kind'), group=job.get('group'), frame=int(job.get('frame', 0)), steps=kk,
            reason=reason, complete=bool(complete), final_ok=bool(l_ok), ok=n_ok, end_frame=e_c,
            pos_rms=float((fv[0] / max(kk, 1)) ** .5) if kk else None,
            rot_rms=float((fv[1] / max(kk, 1)) ** .5) if kk else None,
            onset=None if on < 0 else on, teacher_frac=n_t / max(kk, 1),
            saved=saved[w], mode='live', beta=job.get('beta', 1.), sim='gpu'))

    use_student = any(float(j.get('beta', 1.)) < 1. for j in jobs)
    REASONS = {1: 'dropped', 2: 'tracking', 3: 'command', 4: 'truncate', 5: 'end', 6: 'cap', 7: 'end'}
    pend = []

    def flush_rec():
        """Recorded rows are kept on the GPU for up to 32 controls, then masked and moved in one transfer."""
        if not pend:
            return
        m = torch.cat([p_['m'] for p_ in pend])
        sel = m.nonzero().flatten()
        if len(sel):
            chunks.append({kk: torch.cat([p_[kk] for p_ in pend])[sel].cpu() for kk in pend[0] if kk != 'm'})
        pend.clear()

    started = start(list(range(N)))
    warmup(started)
    n_active = len(started)
    obs = env._observation()
    with torch.inference_mode():
        while n_active:
            act = jix >= 0
            x817 = net.simulation_input(obs)
            a_t = net(x817)
            geo = gsim.geoms(env, ids)
            objp = env._state.object_pose.clone()
            goal = gsim.goal_pose(env).clone()
            cur_in = env.progress.cursor.clone()
            a_s = torch.zeros_like(a_t)
            if use_student:
                need_s = act & (beta < 1.)
                a, hh = st(x817[:, keep][:, None], geo[:, None], objp[:, None], goal[:, None], h)
                a_s = a[:, 0].float()
                h = torch.where(need_s[None, :, None], hh.float(), h)
            teach = (beta >= 1.) | (torch.rand(N, device=dev, generator=gen) < beta)
            a_exec = torch.where(teach[:, None], a_t, a_s)
            if nsteps % P.SNAP_EVERY == 0:
                ring.append((k.clone(), jix.clone(), gsim.take(env, torch.arange(N, device=dev))))
                del ring[:-RING]
            stp = env.step(a_exec, auto_reset=True)
            nsteps += 1
            cur = stp.transition.progress.cursor
            pe, re = gsim.errors(env, stp.state, cur, ref)
            pend.append(dict(m=act & rec, jix=jix.clone(), k=k.clone(), obs=x817, a_t=a_t, a_s=a_s, teacher=teach,
                             geo=geo, obj=objp, goal=goal, cursor_in=cur_in, cursor=cur, pos_err=pe, rot_err=re))
            if len(pend) >= 32:
                flush_rec()
            k += act.long()
            ok = (pe <= 10) & (re <= 15)
            nok += (act & ok).long()
            nteach += (act & teach).long()
            pos2 += torch.where(act, pe ** 2, 0.)
            rot2 += torch.where(act, re ** 2, 0.)
            lastok = torch.where(act, ok, lastok)
            endc = torch.where(act, cur, endc)
            run15 = torch.where(act & (re > 15), run15 + 1, 0)
            new_on = act & (run15 == 10) & (onset < 0)
            onset = torch.where(new_on, k - 10, onset)
            runbad = torch.where(act & ((re > P.TRUNC_DEG) | (pe > P.TRUNC_MM)), runbad + 1, 0)
            fail = act & stp.transition.failure
            cmd = act & stp.action.command_infeasible
            code = torch.zeros(N, dtype=torch.long, device=dev)
            code = torch.where(fail, torch.where(stp.dropped, 1, torch.where(cmd, 3, 2)), code)
            code = torch.where((code == 0) & act & trunc & (runbad >= P.TRUNC_RUN), 4, code)
            alive = act & (code == 0)
            # random object kicks (gt16 rate) on still-running worlds, masked (no host sync)
            kick = (alive & (torch.rand(N, device=dev, generator=gen) < kp)).float()[:, None]
            v = torch.nn.functional.normalize(torch.randn(N, 3, device=dev, generator=gen), dim=-1)
            u = torch.nn.functional.normalize(torch.randn(N, 3, device=dev, generator=gen), dim=-1)
            lin = v * torch.rand(N, 1, device=dev, generator=gen) * kl[:, None] * kick
            ang = u * torch.rand(N, 1, device=dev, generator=gen) * ka[:, None] * kick
            with env.batch.stream():
                q = env.batch.qvel
                q[:, cols[:3]] += lin
                q[:, cols[3:]] += ang
                env._state = env.batch.state()
            endf = alive & stp.transition.reference_end
            code = torch.where(endf, 5, code)
            code = torch.where(alive & ~endf & (k >= maxs), 6, code)
            code = torch.where(alive & (code == 0) & (ctrl >= 0) & (k >= ctrl + sc.START_HOLD), 7, code)
            on_ev = new_on & trunc & (beta < 1.)
            host = torch.stack((code, on_ev.long(), act.long())).cpu().numpy()  # the one host sync per control
            frames += int(host[2].sum())
            for w in np.flatnonzero(host[1]).tolist():
                on = int(onset[w])
                jw = int(jix[w])
                for back in (20, 35, 50):
                    want = on - back
                    cand = [(int(kr[w]), s_) for kr, jr, s_ in ring if int(jr[w]) == jw and 0 <= int(kr[w]) <= want]
                    if want >= 0 and cand:
                        kk, s_ = cand[-1]
                        key = (jobs[jw]['id'], kk)
                        snaps_out[key] = (('gpu', gsim.row(s_, w)), None)
                        saved[w].append(dict(key=list(key), kind='fail', back=back, onset=on,
                                             domain=jobs[jw].get('domain'), hold=0))
            done = np.flatnonzero(host[0])
            if len(done):
                di = torch.as_tensor(done, device=dev)
                ints = torch.stack((jix, k, nok, nteach, endc, onset, lastok.long(), ctrl))[:, di].cpu().numpy()
                flts = torch.stack((pos2, rot2))[:, di].cpu().numpy()
                for c_, w in enumerate(done.tolist()):
                    finish(w, REASONS[int(host[0][w])], ints[:, c_], flts[:, c_])
                jix[di] = -1
                n_active -= len(done)
                started = start(done.tolist())
                n_active += len(started)
                warmup(started)
            obs = env._observation()
            if time.time() - last > 30:
                last = time.time()
                el = last - t0
                log(f'  {len(results)}/{len(jobs)} segs, {frames} frames, {frames / el:.0f} fps, '
                    f'active {n_active}/{N}, steps {nsteps}, gpu {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB')
    flush_rec()
    sec = time.time() - t0
    log(f'done: {len(results)} segs, {frames} frames in {sec:.0f}s ({frames / sec:.0f} fps)')
    # ---- shard in the CPU pool's format: one contiguous block per job, warm rows first
    cat = {kk: torch.cat([c[kk] for c in chunks]).numpy() for kk in chunks[0]} if chunks else {}
    out = {}
    if cat:
        order = np.lexsort((cat['k'], cat['jix']))
        cat = {kk: v[order] for kk, v in cat.items()}
        jid = np.array([jobs[q]['id'] for q in cat['jix']], np.int64)
        blocks = []
        bounds = np.flatnonzero(np.r_[True, cat['jix'][1:] != cat['jix'][:-1], True])
        for a, b in zip(bounds[:-1], bounds[1:]):
            j = int(jid[a])
            wr = warm_rows.get(j) or []
            nw = len(wr)
            live = {kk: v[a:b] for kk, v in cat.items()}
            if nw:
                W = lambda i, dt=np.float32: np.stack([np.asarray(r[i], dt) for r in wr])
                warm = dict(obs=W(0), a_t=W(1), a_s=W(2), teacher=np.array([bool(r[3]) for r in wr]), geo=W(4),
                            obj=W(5), goal=W(6), cursor_in=np.array([r[7] for r in wr], np.int16),
                            cursor=np.array([r[8] for r in wr], np.int16), pos_err=W(9), rot_err=W(10))
            n = b - a
            blk = dict(job=np.full(nw + n, j, np.int32), k=np.arange(nw + n, dtype=np.int32) - nw,
                       warm=np.arange(nw + n) < nw)
            for kk, dt in (('obs', np.float32), ('a_t', np.float32), ('a_s', np.float32), ('teacher', bool),
                           ('geo', np.float32), ('obj', np.float32), ('goal', np.float32), ('cursor_in', np.int16),
                           ('cursor', np.int16), ('pos_err', np.float32), ('rot_err', np.float32)):
                v = live[kk].astype(dt)
                blk[kk] = np.concatenate((warm[kk].astype(dt), v)) if nw else v
            blocks.append(blk)
        out = {kk: np.concatenate([b_[kk] for b_ in blocks]) for kk in blocks[0]}
        # failure snapshots: recorded rows of the same job before the snapshot control (warm rows included), last 48
        starts = {int(b_['job'][0]): b_ for b_ in blocks}
        for key, (s, _) in list(snaps_out.items()):
            b_ = starts.get(key[0])
            hist = []
            if b_ is not None:
                m = np.flatnonzero(b_['k'] < key[1])[-P.HIST:]
                hist = [tuple(b_[f][i] for f in ('obs', 'a_t', 'a_s', 'teacher', 'geo', 'obj', 'goal', 'cursor_in',
                                                 'cursor', 'pos_err', 'rot_err')) for i in m]
            snaps_out[key] = (s, hist)
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    if out:
        np.savez(prefix + '.g00.npz', **out)
    with open(prefix + '.g00.snaps.pkl', 'wb') as fp:
        pickle.dump(snaps_out, fp, protocol=5)
    Path(prefix + '.g00.results.json').write_text(json.dumps(dict(
        results=results, frames=frames, sec=sec, N=N, stored=int(len(out.get('k', []))),
        warmups=sum(1 for j in jobs if j.get('snapdata') is not None),
        peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))))


if __name__ == '__main__':
    main()
