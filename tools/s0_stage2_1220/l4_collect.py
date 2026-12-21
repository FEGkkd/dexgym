"""L4 DAgger collection on N GPU worlds (Warp sim_batch), using the S1 shard format.

Every job start is built by the CPU harness's own reset code (pool._reset on a native world: perturbed pose, rigid
excursion, domain, arm seed, kick0, or a CPU snapshot) and moved into a GPU world as a snapshot row; GPU snapshots
(failure restarts taken here) go back in directly. Per control: Teacher label from the zero-latency 817-d
observation, batched Student with per-world GRU state (snapshot restarts warm the GRU on their recorded preceding
frames first), per-world Bernoulli(beta) execution, gt16 kick rate, onset detection with failure snapshots 20/35/50
controls before onset, truncation after 10 controls beyond 35 deg or 25 mm. The caller runs start-hold
jobs (hold > 0, another reference) and the R0 Teacher snapshot bank on the CPU pool.

The camera clock in each job starts at the first recorded row (including the actual warm prefix).
The GRU, geometry history and frame cache advance together across the warm/live boundary. The shard
keeps the current geometry and labels for replay with jobs.json, never delayed labels or point clouds.

usage: ./run_l4.sh l4_collect.py JOBS.pkl STUDENT.pt OUT_PREFIX N [seed]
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
    from l4_common import FRICTION, clock_for, sensor_seed, validate_files
    from observer import Slots, policy_step
    from projector import D435
    # Camera projections include small matrix multiplies near pixel boundaries.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False  # variable live and warm batch sizes
    jobs_path, student_path, prefix, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    with open(jobs_path, 'rb') as fp:
        jobs = pickle.load(fp)
    if N < 1 or not jobs or len({j['id'] for j in jobs}) != len(jobs):
        raise ValueError('require N > 0 and nonempty jobs with unique IDs')
    clocks = []
    for job in jobs:
        if int(job.get('hold', 0)) or job.get('bank'):
            raise ValueError('route held references and Teacher bank jobs to the CPU pool')
        if job.get('kicks') or job.get('mode', 'live') != 'live':
            raise ValueError('scheduled kicks and counterfactual modes require the evaluation runner')
        if not 0. <= float(job.get('beta', 1.)) <= 1.:
            raise ValueError('invalid Teacher probability')
        if job.get('snapref') is not None and job.get('snapdata') is None:
            raise ValueError('snapshot was not resolved before collection')
        snap = job.get('snapdata')
        nw = len(snap[1]) if snap is not None else 0
        clock = clock_for(job)
        if nw != int(job['camera']['warm']) or nw >= len(clock):
            raise ValueError(f"camera history does not match snapshot for job {job['id']}")
        clocks.append(clock)
    validate_files()
    use_student = any(float(j.get('beta', 1.)) < 1. for j in jobs)
    log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
    dev = torch.device('cuda:0')
    net = sc.teacher().to(dev)
    if use_student:
        from model import load_student
        st, ck = load_student(student_path, dev)
        if st.arch != 'D' or ck['teacher_sha256'] != sc.TEACHER_SHA:
            raise ValueError('require S1-D Student derived from the gt16 Teacher')
        del ck
        # Idle slots are never observed. start() installs the real clock before the first push.
        camera = Slots(D435().to(dev).eval(), None, 'L4', [0] * N, [clocks[0]] * N)
        h = torch.zeros(1, N, st.hidden, device=dev)
    needs_policy = np.zeros(N, dtype=bool)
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
    min_valid = Z(v=1024)
    short_frames = Z()
    domain = torch.ones(N, 4, device=dev)
    saved = [[] for _ in range(N)]
    warm_rows = {}         # job id -> list of recorded preceding rows (11-tuples)
    # Capture every fifth local control, even when an asynchronous world starts between global ticks.
    # Address snapshots by absolute tick. A reused slot cannot refer back into an earlier job.
    ring = {}
    born = np.zeros(N, dtype=np.int64)
    snapshot_enabled = np.zeros(N, dtype=bool)
    queue = list(range(len(jobs)))[::-1]
    results, snaps_out = [], {}
    chunks = []
    frames = 0
    t0 = last = time.time()
    nsteps = 0

    def start(worlds):
        """Reset `worlds` (list) to the next queued jobs. Returns the list of (world, job index) started."""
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
            dom[0] *= FRICTION / .7
            domain[w] = torch.tensor(dom, device=dev)
            rows.append(r)
            idx.append(w)
            warm_rows[job['id']] = warm
            started.append((w, q))
            needs_policy[w] = float(job.get('beta', 1.)) < 1.
            born[w] = nsteps
            snapshot_enabled[w] = needs_policy[w] and job.get('record', False) and job.get('truncate', False)
            if needs_policy[w]:
                camera.reset(w, sensor_seed(job), clocks[q])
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
            if use_student:
                h[:, it] = 0.
                min_valid[it] = 1024
                short_frames[it] = 0
            gsim.restore(env, idx, rows, domain=domain)
        return started

    def advance(worlds, rows, x817, geo, obj, goal):
        """One control on compact inputs. worlds and rows are the same slot IDs on host and device."""
        frame = camera.observe(geo, obj, slots=worlds)
        valid = frame['available'].clamp_max(1024)
        min_valid[rows] = torch.minimum(min_valid[rows], valid)
        short_frames[rows] += (valid < 1024).long()
        # Slots reuses repeated camera frames. Current x, goal and GRU still advance on every control,
        # including controls where the Bernoulli draw will execute the Teacher's action.
        a, hh = policy_step(st, x817.index_select(1, keep)[:, None], goal[:, None],
                            frame['cloud'][:, None], h.index_select(1, rows))
        h.index_copy_(1, rows, hh.float())
        return a[:, 0].float()

    @torch.inference_mode()
    def warmup(started):
        """Push the actual prefix in time order. Only worlds with a row at that step may advance."""
        group = [(w, warm_rows[jobs[q]['id']]) for w, q in started if needs_policy[w]]
        group.sort(key=lambda item: -len(item[1]))
        if not group or not group[0][1]:
            return
        # Longest prefixes first, so each (possibly shrinking) batch is a contiguous slice.
        # Pack in time-major order and upload each field once even with heterogeneous warm_k.
        worlds = np.array([w for w, _ in group], dtype=np.int64)
        rows = torch.as_tensor(worlds, device=dev)
        lengths = np.array([len(wr) for _, wr in group])
        sizes = [int((lengths > t).sum()) for t in range(lengths[0])]
        seq = [group[i][1][t] for t, size in enumerate(sizes) for i in range(size)]
        data = [torch.as_tensor(np.stack([r[f] for r in seq]), device=dev, dtype=torch.float32)
                for f in (0, 4, 5, 6)]
        offset = 0
        for size in sizes:
            advance(worlds[:size], rows[:size], *(v[offset:offset + size] for v in data))
            offset += size

    def policy_indices():
        worlds = np.flatnonzero(needs_policy)
        return worlds, torch.as_tensor(worlds, device=dev)

    def finish(w, reason, iv, fv):
        q, kk, n_ok, n_t, e_c, on, l_ok, c_, valid, short = (int(x) for x in iv)
        job = jobs[q]
        if needs_policy[w] and camera.times[w] != len(warm_rows[job['id']]) + kk:
            raise RuntimeError('camera did not advance exactly once per recorded control')
        complete = (reason == 'end' and c_ >= 0 and kk == c_ + sc.START_HOLD) or \
                   (reason == 'end' and job.get('snapdata') is not None)
        results.append(dict(
            id=job['id'], kind=job.get('kind'), group=job.get('group'), frame=int(job.get('frame', 0)), steps=kk,
            reason=reason, complete=bool(complete), final_ok=bool(l_ok), ok=n_ok, end_frame=e_c,
            pos_rms=float((fv[0] / max(kk, 1)) ** .5) if kk else None,
            rot_rms=float((fv[1] / max(kk, 1)) ** .5) if kk else None,
            onset=None if on < 0 else on, teacher_frac=n_t / max(kk, 1),
            saved=saved[w], mode='live', beta=job.get('beta', 1.), sim='gpu',
            l4_min_valid=valid if needs_policy[w] else None,
            l4_short_frames=short if needs_policy[w] else None))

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
    worlds, rows = policy_indices()
    n_active = len(started)
    obs = env._observation()
    with torch.inference_mode():
        while n_active:
            act = jix >= 0
            x817 = net.simulation_input(obs)
            a_t = net(x817)
            geo = gsim.geoms(env, ids).float()
            objp = env._state.object_pose.clone().float()
            goal = gsim.goal_pose(env).clone().float()
            cur_in = env.progress.cursor.clone()
            a_s = torch.zeros_like(a_t)
            if len(worlds):
                inputs = (x817, geo, objp, goal)
                if len(worlds) != N:
                    inputs = tuple(v.index_select(0, rows) for v in inputs)
                a_s.index_copy_(0, rows, advance(worlds, rows, *inputs))
            teach = (beta >= 1.) | (torch.rand(N, device=dev, generator=gen) < beta)
            a_exec = torch.where(teach[:, None], a_t, a_s)
            ring.pop(nsteps - RING * P.SNAP_EVERY, None)
            capture = np.flatnonzero(snapshot_enabled & ((nsteps - born) % P.SNAP_EVERY == 0))
            if len(capture):
                ring[nsteps] = (capture, gsim.take(env, torch.as_tensor(capture, device=dev)))
            stp = env.step(a_exec, auto_reset=True)
            nsteps += 1
            cur = stp.transition.progress.cursor.clone()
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
            run15 = torch.where(act & (re > P.ONSET_DEG), run15 + 1, 0)
            new_on = act & (run15 == P.ONSET_RUN) & (onset < 0)
            onset = torch.where(new_on, k - P.ONSET_RUN, onset)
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
            on_ev = new_on & trunc & rec & (beta < 1.)
            host = torch.stack((code, on_ev.long(), act.long(), onset, jix)).cpu().numpy()
            frames += int(host[2].sum())
            for w in np.flatnonzero(host[1]).tolist():
                on, jw = int(host[3, w]), int(host[4, w])
                for back in (20, 35, 50):
                    want = on - back
                    if want < 0:
                        continue
                    kk = want - want % P.SNAP_EVERY
                    captured, states = ring[int(born[w]) + kk]
                    i = int(np.searchsorted(captured, w))
                    if i >= len(captured) or captured[i] != w:
                        raise RuntimeError('missing physics snapshot for active world')
                    key = (jobs[jw]['id'], kk)
                    snaps_out[key] = (('gpu', gsim.row(states, i)), None)
                    saved[w].append(dict(key=list(key), kind='fail', back=back, onset=on,
                                         domain=jobs[jw].get('domain'), hold=0))
            done = np.flatnonzero(host[0])
            if len(done):
                di = torch.as_tensor(done, device=dev)
                ints = torch.stack((jix, k, nok, nteach, endc, onset, lastok.long(), ctrl,
                                    min_valid, short_frames))[:, di].cpu().numpy()
                flts = torch.stack((pos2, rot2))[:, di].cpu().numpy()
                for c_, w in enumerate(done.tolist()):
                    finish(w, REASONS[int(host[0][w])], ints[:, c_], flts[:, c_])
                jix[di] = -1
                needs_policy[done] = False
                snapshot_enabled[done] = False
                n_active -= len(done)
                started = start(done.tolist())
                n_active += len(started)
                warmup(started)
                worlds, rows = policy_indices()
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
            if not np.array_equal(live['k'], np.arange(n)) or nw + n > len(clocks[int(cat['jix'][a])]):
                raise RuntimeError(f'noncontiguous controls or insufficient camera trace in job {j}')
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
            b_ = starts[key[0]]
            m = np.flatnonzero(b_['k'] < key[1])[-P.HIST:]
            hist = [tuple(b_[f][i] for f in ('obs', 'a_t', 'a_s', 'teacher', 'geo', 'obj', 'goal', 'cursor_in',
                                             'cursor', 'pos_err', 'rot_err')) for i in m]
            snaps_out[key] = (s, hist)
    if any(hist is None for _, hist in snaps_out.values()):
        raise RuntimeError('snapshot recorded without its preceding rows')
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    if out:
        np.savez(prefix + '.g00.npz', **out)
    with open(prefix + '.g00.snaps.pkl', 'wb') as fp:
        pickle.dump(snaps_out, fp, protocol=5)
    Path(prefix + '.g00.results.json').write_text(json.dumps(dict(
        results=results, frames=frames, sec=sec, N=N, stored=int(len(out.get('k', []))),
        warmups=sum(1 for j in jobs if float(j.get('beta', 1.)) < 1. and j['camera']['warm']),
        peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))))


if __name__ == '__main__':
    main()
