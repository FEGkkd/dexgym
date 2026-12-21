"""Round 0 (teacher demos + BC) and DAgger rounds. Resumable: rounds/rNN.pt holds model+optimizer after round NN.

usage: ./run.sh dagger.py --arch D --out runs/S1-D_s1000 --rounds 5 ...

fixed_workspace copy (2026-12-19): --arch D|A builds the fixed-W-grid Student (model.py), --init-seed seeds its
initialisation, --r0-src links the round-0 Teacher demonstrations of an earlier run (beta=1, identical for every
Student) instead of re-collecting them, --fixed-batch keeps the window count constant in every round (no adaptive
batch), and every round logs the fixed-grid coverage of the newly stored frames (coverage.py).
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
LOG = HERE / 'logs/dagger.log'


def log(*a):
    s = time.strftime('%m-%d %H:%M:%S ') + ' '.join(map(str, a))
    print(s, flush=True)
    with open(LOG, 'a') as fp:
        fp.write(s + '\n')


def beta_for(r):
    return {0: 1., 1: .5, 2: .25}.get(r, 0.)


def dev_score(res):
    """Selection key (pre-registered): completions, then per-step in-band count, then -rotation RMSE."""
    import numpy as np
    comp = sum(r['complete'] for r in res)
    ok = sum(r['ok'] for r in res)
    w = np.array([r['steps'] for r in res], float)
    rr = np.array([r['rot_rms'] or 0. for r in res], float)
    rot = float(np.sqrt((w * rr ** 2).sum() / max(1., w.sum())))
    return dict(complete=int(comp), cases=len(res), ok=int(ok), rot_rmse=round(rot, 3),
                nominal_steps=next((r['steps'] for r in res if r['group'] == 'nominal'), None),
                nominal_complete=next((r['complete'] for r in res if r['group'] == 'nominal'), None),
                median_steps=float(np.median([r['steps'] for r in res])),
                key=[int(comp), int(ok), -rot])


def load_snaps(d):
    import pickle
    out = {}
    for f in sorted(d.glob('shard.*.snaps.pkl')):
        with open(f, 'rb') as fp:
            out.update(pickle.load(fp))
    return out


def collect_hybrid(r, jobs, pool, policy, rd, OUT, args, student):
    """Hold-0 jobs on GPU worlds (subprocess) while start-hold jobs run on the CPU pool. Returns pool-style results."""
    import pickle
    import subprocess
    import torch
    gj = [j for j in jobs if int(j.get('hold', 0)) == 0]
    cj = [j for j in jobs if int(j.get('hold', 0)) != 0]
    with open(rd / 'gpu_jobs.pkl', 'wb') as fp:
        pickle.dump(gj, fp, protocol=5)
    torch.cuda.empty_cache()
    t0 = time.time()
    glog = open(OUT / f'logs/gpu_collect_r{r:02d}.log', 'w')
    proc = subprocess.Popen(['bash', str(HERE / 'run.sh'), 'gpu_collect.py', str(rd / 'gpu_jobs.pkl'),
                             str(OUT / f'rounds/r{r - 1:02d}.student.pt'), str(rd / 'shard'), str(args.gpu_N),
                             str(args.seed_base + r)], stdout=glog, stderr=subprocess.STDOUT)
    log(f'round {r}: GPU collector pid {proc.pid}: {len(gj)} jobs on {args.gpu_N} worlds; CPU pool: {len(cj)} hold jobs')
    res, frames, _ = pool.run(cj, policy, log=log, every=60) if cj else ([], 0, 0.)
    rc = proc.wait()
    glog.close()
    (rd / 'gpu_jobs.pkl').unlink(missing_ok=True)
    rf = rd / 'shard.g00.results.json'
    if rc != 0 or not rf.exists():
        log(f'round {r}: GPU collector failed (rc {rc}); running its {len(gj)} jobs on the CPU pool')
        for f in rd.glob('shard.g00.*'):
            f.rename(f.with_name(f.name + '.failed'))
        g_res, g_frames, _ = pool.run(gj, policy, log=log, every=60)
        return res + g_res, frames + g_frames, time.time() - t0, dict(failed=True, rc=rc)
    g = json.loads(rf.read_text())
    sec = time.time() - t0
    log(f'round {r}: GPU {g["frames"]} frames in {g["sec"]:.0f}s ({g["frames"] / max(g["sec"], 1):.0f} fps, peak '
        f'{g["peak_gb"]} GB torch) + CPU {frames} frames; wall {sec:.0f}s')
    info = dict(N=args.gpu_N, frames=g['frames'], sec=round(g['sec']), fps=round(g['frames'] / max(g['sec'], 1)),
                peak_torch_gb=g['peak_gb'], cpu_frames=frames, jobs_gpu=len(gj), jobs_cpu=len(cj))
    return res + g['results'], frames + g['frames'], sec, info


def strip(res):
    return [{k: v for k, v in r.items() if k != 'trace'} for r in res]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rounds', type=int, default=13)
    ap.add_argument('--frames0', type=int, default=150000)
    ap.add_argument('--frames', type=int, default=100000)
    ap.add_argument('--steps0', type=int, default=6000)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--batch', type=int, default=416)
    ap.add_argument('--batch-max', type=int, default=512)
    ap.add_argument('--mem-target', type=float, default=24.5)
    ap.add_argument('--window', type=int, default=24)
    ap.add_argument('--burn', type=int, default=8)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--teacher-lr-scale', type=float, default=.2)
    ap.add_argument('--workers', type=int, default=28)
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--out', default=str(HERE))
    # GPU (Warp) sampling from round --gpu-from on: hold-0 jobs on --gpu-N GPU worlds (subprocess, gpu_collect.py),
    # start-hold jobs on the CPU pool at the same time; --gpu-frames per round. Falls back to the CPU pool on error.
    ap.add_argument('--gpu-from', type=int, default=10 ** 6)
    ap.add_argument('--gpu-N', type=int, default=1536)
    ap.add_argument('--gpu-frames', type=int, default=None)
    ap.add_argument('--data-store', default='cuda', choices=('cuda', 'cpu'))
    # truncation threshold from takeover_buckets.py (collection from the restart on; older frames beyond it get loss
    # weight 0, counted in logs/rounds.jsonl 'masked')
    ap.add_argument('--rsi-share', type=float, default=0.)
    ap.add_argument('--zero-mid', type=float, default=0.)
    ap.add_argument('--rsi-from', type=int, default=4)
    ap.add_argument('--trunc-deg', type=float, default=35.)
    ap.add_argument('--trunc-mm', type=float, default=25.)
    ap.add_argument('--arch', required=True, choices=('D', 'A'))
    ap.add_argument('--init-seed', type=int, default=None, help='default: --seed-base')
    ap.add_argument('--seed-base', type=int, default=1000, help='task seed = base + round (R8 rule for 1000); '
                    'training-batch seed = round + base - 1000 (PLAN: paired seeds 2000, 3000)')
    ap.add_argument('--r0-src', default=None, help='directory holding round-0 teacher shards to link (read only)')
    ap.add_argument('--fixed-batch', action='store_true')
    args = ap.parse_args()
    if args.init_seed is None:
        args.init_seed = args.seed_base
    assert not (args.r0_src and args.seed_base != 1000), "linked R8 round-0 data was collected with task seed 1000"
    global LOG
    OUT = Path(args.out) if Path(args.out).is_absolute() else HERE / args.out
    for d in ('rounds', 'data', 'logs'):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    LOG = OUT / 'logs/dagger.log'
    import numpy as np
    import torch
    import simcore as sc
    import jobs as J
    from model import Student, CloudTemplate, build_template
    import coverage as COV
    from pool import Pool, StudentRunner
    from train import Data, make_opt, train, holdout_mse
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    (OUT / 'rounds').mkdir(exist_ok=True)
    (OUT / 'data').mkdir(exist_ok=True)
    (OUT / 'logs').mkdir(exist_ok=True)
    env = sc.make_env()
    tpl_args = build_template(env)
    torch.manual_seed(args.init_seed)
    student = Student(CloudTemplate(**tpl_args), arch=args.arch).from_teacher(sc.teacher()).cuda()
    student.channels_last()
    n_params = sum(p.numel() for p in student.parameters())
    n_vis = sum(p.numel() for p in student.vis.parameters())
    torch.backends.cudnn.benchmark = True
    opt = make_opt(student, args.lr, args.teacher_lr_scale)
    if not (OUT / 'rounds/init.pt').exists():
        torch.save(dict(state=student.state_dict(), args=vars(args), arch=args.arch, template=tpl_args,
                        teacher_sha256=sc.TEACHER_SHA), OUT / 'rounds/init.pt')
    done = sorted(int(p.stem[1:]) for p in (OUT / 'rounds').glob('r[0-9][0-9].pt'))
    start = done[-1] + 1 if done else 0
    import os
    os.environ['S1_TRUNC_DEG'], os.environ['S1_TRUNC_MM'] = str(args.trunc_deg), str(args.trunc_mm)
    import pool as _pool
    _pool.TRUNC_DEG, _pool.TRUNC_MM = args.trunc_deg, args.trunc_mm
    trunc = None if (args.trunc_deg, args.trunc_mm) == (35., 25.) else (args.trunc_deg, args.trunc_mm)
    data = Data(store=args.data_store, trunc=trunc)
    for r in range(start):
        data.add_files(glob.glob(str(OUT / f'data/r{r:02d}/shard.*.npz')), r)
    if start:
        ck = torch.load(OUT / f'rounds/r{start - 1:02d}.pt', map_location='cuda', weights_only=False)
        student.load_state_dict(ck['state'])
        opt.load_state_dict(ck['opt'])
        log('resume after round', start - 1, 'frames', data.n)
    log('args', json.dumps(vars(args)))
    pool = Pool(args.workers, args.K)
    log('pool ready', args.workers, 'x', args.K)
    dev = J.dev_jobs()
    bank_snaps = bank_meta = None
    batch, peak_prev, data_prev = args.batch, None, None
    per_max = 0.
    if (OUT / 'logs/rounds.jsonl').exists():
        for l in open(OUT / 'logs/rounds.jsonl'):
            d = json.loads(l)
            per_max = max(per_max, (d['gpu_peak_gb'] - d.get('data_gpu_gb', 0.) - 1.) / d['batch'])
    for r in range(start, args.rounds):
        rd = OUT / f'data/r{r:02d}'
        rd.mkdir(exist_ok=True)
        beta = beta_for(r)
        if r == 0:
            jobs = J.round0_jobs(args.frames0, seed=args.seed_base)
        else:
            if bank_snaps is None:
                bank_meta = [dict(s, round=0) for seg in json.loads((OUT / 'data/r00/segments.json').read_text())
                             for s in seg['saved'] if s['kind'] == 'bank']
                bank_snaps = load_snaps(OUT / 'data/r00')
                log(f'teacher bank: {len(bank_meta)} snapshots')
            prev = json.loads((OUT / f'data/r{r - 1:02d}/segments.json').read_text())
            fails = [dict(s, round=r - 1) for seg in prev for s in seg['saved'] if s['kind'] == 'fail']
            fail_snaps = load_snaps(OUT / f'data/r{r - 1:02d}') if fails else {}
            use_gpu = r >= args.gpu_from
            nfr = args.gpu_frames if (use_gpu and args.gpu_frames) else args.frames
            jobs = J.dagger_jobs(r, nfr, beta, seed=args.seed_base + r, bank=bank_meta, fails=fails,
                                 rsi=args.rsi_share if r >= args.rsi_from else 0.,
                                 zero_mid=args.zero_mid if r >= args.rsi_from else 0.)
            for j in jobs:
                if 'snapref' in j:
                    src = bank_snaps if j['kind'] == 'mid' else fail_snaps
                    stash, rows = src[tuple(j['snapref'])]
                    j['snapdata'] = (stash, rows[len(rows) - j['warm_k']:] if j['warm_k'] else [])
            log(f'round {r}: {len(fails)} failure-restart snapshots from round {r - 1}')
        log(f'round {r}: beta {beta}, {len(jobs)} jobs '
            f'{ {k: sum(j["kind"] == k for j in jobs) for k in ("full", "mid", "focus", "rsi")} }')
        student.eval()
        policy = None
        if r > 0:
            runner = StudentRunner(student, args.workers * args.K, jobs=jobs)
            policy = lambda e: runner(e, args.K)
        gpu_info = None
        if r == 0 and args.r0_src:
            src = Path(args.r0_src)
            for f in sorted(src.iterdir()):
                if f.name.startswith('shard.') and not f.name.endswith('.failed'):
                    (rd / f.name).unlink(missing_ok=True)
                    (rd / f.name).symlink_to(f)
            res = json.loads((src / 'segments.json').read_text())
            jobs = json.loads((src / 'jobs.json').read_text())
            frames, sec = int(sum(x['steps'] for x in res)), 0.
            log(f'round 0: linked {len(res)} teacher segments ({frames} frames) from {src} (not re-collected)')
        elif r > 0 and r >= args.gpu_from:
            res, frames, sec, gpu_info = collect_hybrid(r, jobs, pool, policy, rd, OUT, args, student)
        else:
            res, frames, sec = pool.run(jobs, policy, log=log, every=60)
        if not (r == 0 and args.r0_src):
            pool.flush(rd / 'shard')
        (rd / 'segments.json').write_text(json.dumps(strip(res)))
        (rd / 'jobs.json').write_text(json.dumps([{k: v for k, v in j.items() if k != 'snapdata'} for j in jobs]))
        for j in jobs:
            j.pop('snapdata', None)
        kinds = {}
        for k in ('full', 'mid', 'focus', 'rsi'):
            g = [x for x in res if x['kind'] == k]
            if g:
                kinds[k] = dict(n=len(g), frames=int(sum(x['steps'] for x in g)),
                                complete=int(sum(x['complete'] for x in g)),
                                truncated=int(sum(x['reason'] == 'truncate' for x in g)),
                                failed=int(sum(x['reason'] in ('tracking', 'dropped', 'command') for x in g)),
                                onsets=int(sum(x['onset'] is not None for x in g)),
                                median_steps=float(np.median([x['steps'] for x in g])))
        n_new = data.add_files(glob.glob(str(rd / 'shard.*.npz')), r)
        log(f'round {r}: collected {frames} frames in {sec:.0f}s ({frames / max(sec, 1e-9):.0f} fps); stored {n_new} '
            f'(incl. warm-up rows); GRU warm-ups {runner.warmups if policy else 0}; '
            f'total {data.n}; {json.dumps(kinds)}')
        cov = COV.round_coverage(glob.glob(str(rd / 'shard.*.npz')), student.template)
        log(f'round {r}: fixed-grid coverage {json.dumps(cov)}')
        disk = sum(f.stat().st_size for f in rd.iterdir() if not f.is_symlink())
        pre = holdout_mse(student, data) if r > 0 else None
        steps = args.steps0 if r == 0 else args.steps
        # adaptive window count: keep the PyTorch allocation peak near --mem-target GB (data buffer is on the GPU,
        # so the batch shrinks as the data grows). Proportional update from the previous round's measured peak.
        data_gb = data.gpu_gb
        if peak_prev is not None and not args.fixed_batch:
            # per-window cost = the largest seen so far (peaks vary between rounds with the same batch, e.g. 24.2 vs
            # 17.1 GB at 448, so the last round alone can overshoot into an out-of-memory batch)
            per_max = max(per_max, (peak_prev - data_prev - 1.) / batch)
            per = max(1e-4, per_max)
            batch = int(np.clip((args.mem_target - data_gb - 1.) / per // 32 * 32, 128, args.batch_max))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        log(f'round {r}: training {steps} steps, batch {batch} x {args.window}, data on GPU {data_gb:.2f} GB, '
            f'host {data.host_gb:.2f} GB')
        t0 = time.time()
        hist = train(student, opt, data, steps, B=batch, L=args.window, burn=args.burn, seed=r + args.seed_base - 1000,
                     log=log, every=500)
        tsec = time.time() - t0
        peak_prev, data_prev = torch.cuda.max_memory_allocated() / 2 ** 30, data_gb
        log(f'round {r}: training peak {peak_prev:.2f} GB allocated, {tsec / steps:.3f} s/step')
        torch.save(dict(state=student.state_dict(), opt=opt.state_dict(), round=r, args=vars(args)),
                   OUT / f'rounds/r{r:02d}.pt')
        torch.save(dict(state=student.state_dict(), round=r, template=tpl_args, teacher_sha256=sc.TEACHER_SHA,
                        arch=args.arch, init_seed=args.init_seed), OUT / f'rounds/r{r:02d}.student.pt')
        runner = StudentRunner(student.eval(), args.workers * args.K, jobs=dev)
        dres, _, dsec = pool.run(dev, lambda e: runner(e, args.K))
        score = dev_score(dres)
        (OUT / f'rounds/r{r:02d}.dev.json').write_text(json.dumps(dict(score=score, cases=dres)))
        summary = dict(round=r, arch=args.arch, init_seed=args.init_seed, seed_base=args.seed_base, task_seed=args.seed_base + r, params=n_params,
                       vis_params=n_vis, coverage=cov, disk_bytes_round=disk, beta=beta, jobs=len(jobs), frames=frames, stored=n_new, total=data.n,
                       batch=batch, window=args.window, gpu_peak_gb=round(peak_prev, 2), data_gpu_gb=round(data_gb, 2),
                       envs=args.workers * args.K, gpu=gpu_info, data_host_gb=round(data.host_gb, 2),
                       trunc=[args.trunc_deg, args.trunc_mm], masked=data.masked,
                       collect_sec=round(sec), kinds=kinds, train_steps=steps, train_sec=round(tsec),
                       mse_new_data_before_training=pre, train=hist[-1], dev=score, dev_sec=round(dsec))
        with open(OUT / 'logs/rounds.jsonl', 'a') as fp:
            fp.write(json.dumps(summary) + '\n')
        log(f'round {r} DONE: dev {json.dumps(score)} | loss {hist[-1]["loss"]:.5f} | train {tsec:.0f}s')
    pool.close()
    log('all rounds done')


if __name__ == '__main__':
    main()
