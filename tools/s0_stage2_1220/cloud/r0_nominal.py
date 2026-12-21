"""Read-only L4 paired nominal evaluation with CPU physics and CUDA Student/D435.

From the staged tools/s0_stage2_1220 directory, use a separate launcher to
leave run_l4.sh and the training resume fingerprint unchanged:

    sed 's/|l4_probe.py|/|l4_probe.py|r0_nominal.py|/' run_l4.sh > run_nominal.sh
    bash run_nominal.sh r0_nominal.py --checkpoint R8 --out r8.json --workers 9
    bash run_nominal.sh r0_nominal.py --checkpoint /path/to/rounds/r00.student.pt --out r0.json
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


HORIZON = 944
PROFILES = ('normal', 'busy', 'load')
SEEDS = (1000, 1001, 1002)
# Historical dev_00 after zero_run.fixed(), before assigning unique pool IDs.
JOB_SHA = 'e9c889eebe558e1d558c132ef8c2e328a0aeefc314198e7db8724fcd04483fe7'
INITIAL_SHA = '4545a5b3da6d2d3fa341294f55aea407fd30f6be214d42f91a9354fd1a2ad4da'


def plan():
    from l4_common import S1, attach
    import jobs

    if not (S1 / 'dev_cases.json').is_file():
        raise FileNotFoundError('require frozen dev_cases.json')
    base = dict(jobs.dev_jobs()[0], domain=[1.] * 4, beta=0., trace=True, record=False, truncate=False)
    if hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest() != JOB_SHA:
        raise ValueError('nominal physics job differs from zero_sensor')
    result = []
    for profile in PROFILES:
        for seed in SEEDS:
            job = attach(dict(base, id=base['id'] + len(result)), profile, seed)
            if job['camera']['steps'] != HORIZON or job['camera']['warm']:
                raise ValueError('expected a full nominal episode without a warm prefix')
            result.append(job)
    return result


def load_frozen(checkpoint):
    import torch
    from l4_common import R8, R8_SHA, GT_SHA, load_r8, sha
    from model import load_student

    path = R8 if checkpoint == 'R8' else Path(checkpoint).expanduser().resolve()
    digest = sha(path)
    base, _ = load_r8('cuda')
    if digest == R8_SHA:
        model, label = base, 'S1-D@R8'
    else:
        model, ck = load_student(path, device='cuda')
        if (ck.get('arch') != 'D' or ck.get('level') != 'L4' or ck.get('source_sha256') != R8_SHA
                or ck.get('teacher_sha256') != GT_SHA or not isinstance(ck.get('round'), int)):
            raise ValueError('expected an L4 rNN.student.pt export derived from S1-D@R8')
        if any(not torch.equal(getattr(model, k), getattr(base, k)) for k in ('mean', 'std')):
            raise ValueError('R8 normalization changed')
        if any(not torch.equal(v, model.template.state_dict()[k])
               for k, v in base.template.state_dict().items()):
            raise ValueError('R8 template changed')
        label = f"L4@R{ck['round']}"
    return model.requires_grad_(False).eval(), dict(path=str(path), label=label, sha256=digest)


def rollout(student, jobs, workers):
    import numpy as np
    import pool
    from l4_cpu import Pool, StudentRunner

    # Probe the same native reset used by the workers. This is one check of
    # their shared configuration, not a per-step friction measurement.
    slot = pool.Slot()
    pool._reset(slot, jobs[0])
    mu = float(slot.env.domain.factors[0, 0]) * .7
    if not abs(mu - .22) < 1e-6:
        raise ValueError(f'unexpected effective friction {mu}')
    del slot

    runner = StudentRunner(student, workers, device='cuda', jobs=jobs)
    initial = {}
    actions = {j['id']: hashlib.sha256() for j in jobs}
    available = {j['id']: [] for j in jobs}

    def policy(entries):
        # A fixed microbatch of one makes policy and camera shapes independent
        # of OS scheduling, worker count and failures in paired trajectories.
        out = {}
        for key, row in entries:
            jid = row['job']
            if row['k'] == 0:
                raw = b''.join(row[k].tobytes() for k in ('x', 'geo', 'obj', 'goal'))
                initial[jid] = hashlib.sha256(raw).hexdigest()
            action = runner([(key, row)], 1)[key]
            if action.shape != (52,) or not np.isfinite(action).all():
                raise ValueError('bad Student command')
            out[key] = action
            actions[jid].update(action.tobytes())
            available[jid].append(int(runner.stream.cached['available'][key[0]]))
        return out

    native = Pool(workers, 1)
    try:
        rows, frames, seconds = native.run(jobs, policy, log=print)
        if any(n or snaps for n, snaps in native.flush(None)):
            raise RuntimeError('unexpected training records')
    finally:
        native.close()
    if (len(rows) != len(jobs) or {r['id'] for r in rows} != set(actions)
            or len(initial) != len(jobs) or len(set(initial.values())) != 1):
        raise RuntimeError('missing cases or different initial physics inputs')
    if frames != sum(map(len, available.values())) or runner.warmups:
        raise RuntimeError('unexpected inference count or warm-up')
    for row in rows:
        jid = row['id']
        n = row['steps']
        # An infeasible command is evaluated but the simulator does not advance.
        if len(available[jid]) != n + int(row['reason'] == 'command'):
            raise RuntimeError('policy and physics step counts disagree')
        row.update(initial=initial[jid], action_sha=actions[jid].hexdigest(),
                   available=available[jid][:n], policy_calls=len(available[jid]))
        annotate(row, runner.clocks[jid], runner.seeds[jid])
    rows.sort(key=lambda r: r['id'])
    return rows, dict(probe_mu=mu, seconds=seconds, policy_calls=frames, workers=workers,
                      microbatch=1, initial_matches_zero_sensor=rows[0]['initial'] == INITIAL_SHA)


def annotate(row, clock, seed):
    import numpy as np
    from timing import DT

    n, trace = row['steps'], row['trace']
    if (row['teacher_frac'] != (0. if n else None) or row['beta'] or row['mode'] != 'live'
            or row['saved'] or not 0 <= row['ok'] <= n <= HORIZON
            or row['complete'] != (n == HORIZON and row['reason'] == 'end')
            or any(len(trace[k]) != n for k in ('cursor', 'pos', 'rot'))):
        raise RuntimeError(f"invalid nominal rollout {row['id']}")
    t = np.arange(n) * DT
    if clock.overrun[:n].any() or (clock.arrival_ms[:n] > t + 1e-6).any():
        raise RuntimeError('noncausal camera or insufficient history')
    row.update(profile=clock.profile, level='L4_' + clock.profile, seed=seed, horizon=HORIZON,
               passed=row['complete'] and row['final_ok'], ok_pct=100 * row['ok'] / HORIZON,
               pos_end=trace['pos'][-1] if n else None, rot_end=trace['rot'][-1] if n else None,
               start_ms=float(clock.start_ms), frames=clock.frame[:n].tolist(),
               repeat=clock.repeat[:n].tolist(), cold=clock.cold[:n].tolist(),
               age_depth_ms=(t - clock.depth_ms[:n]).tolist(), age_rgb_ms=(t - clock.rgb_ms[:n]).tolist(),
               arrival_ms=clock.arrival_ms[:n].tolist(), overrun=int(clock.overrun[:n].sum()))


def summarize(rows):
    total = len(rows) * HORIZON
    return dict(cases=len(rows), planned_steps=total, steps=sum(r['steps'] for r in rows),
                complete=sum(r['complete'] for r in rows), final_ok=sum(r['final_ok'] for r in rows),
                passed=sum(r['passed'] for r in rows), ok=sum(r['ok'] for r in rows),
                ok_pct=100 * sum(r['ok'] for r in rows) / total)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--checkpoint', required=True, help='R8 or a trusted .student.pt path')
    parser.add_argument('--out', required=True, type=Path, help='new JSON file')
    parser.add_argument('--workers', type=int, default=9)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    out = args.out.expanduser().absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import numpy as np
    import torch
    from l4_common import HERE, S1, camera_fingerprint, sha

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for Student and camera')
    torch.set_num_threads(1)
    torch.manual_seed(1000)
    np.random.seed(1000)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    student, checkpoint = load_frozen(args.checkpoint)
    jobs = plan()
    print('evaluating', checkpoint, flush=True)
    rows, runtime = rollout(student, jobs, min(args.workers, len(jobs)))
    if sha(checkpoint['path']) != checkpoint['sha256']:
        raise RuntimeError('checkpoint changed during evaluation')
    summary = summarize(rows)
    summary['by_profile'] = {p: summarize([r for r in rows if r['profile'] == p]) for p in PROFILES}
    files = [Path(__file__).resolve(), HERE/'l4_cpu.py', HERE/'l4_common.py', HERE/'observer.py',
             HERE/'projector.py', HERE/'timing.py', S1/'pool.py', S1/'simcore.py', S1/'model.py', S1/'jobs.py']
    report = dict(schema=1, checkpoint=checkpoint, job_sha=JOB_SHA, jobs=jobs, friction=.22,
                  physics='native CPU', inference='CUDA Student (BF16 visual trunk) + D435',
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(), runtime=runtime,
                  code={str(f.relative_to(HERE.parent)): sha(f) for f in files}, camera=camera_fingerprint(),
                  summary=summary, cases=rows)
    encoded = json.dumps(report, allow_nan=False) + '\n'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as f:
        f.write(encoded)
    print(json.dumps(summary), out, flush=True)


if __name__ == '__main__':
    main()
