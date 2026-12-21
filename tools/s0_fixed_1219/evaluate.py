"""Final evaluation on the verified CPU harness (PLAN section 5, locked): pick the checkpoint by the dev key
(completions, then in-band controls, then -rotation RMSE), then E1 nominal, E2 gt_suite 185 (Teacher 183/185) and E3
ablations (nominal + offset_hard + kick_angular_hard; live / freeze_tgt / freeze_center / freeze_cur / replay_cur), and
the Stage 1 gate. usage: ./run.sh evaluate.py [--round NN] [--workers 24 --K 12]"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def teacher_nominal_sequence():
    """Teacher nominal rollout on the CPU harness: hand geom poses and object pose before each control (replay_cur)."""
    import numpy as np
    import torch
    import simcore as sc
    net = sc.teacher()
    env = sc.make_env()
    obs = sc.reset(env, 0)
    hg = sc.HandGeoms(env)
    geo, obj = [], []
    with torch.inference_mode():
        for _ in range(sc.N_STEPS):
            geo.append(hg(env))
            obj.append(env._state.object_pose[0].numpy().astype(np.float32))
            step = env.step(net.simulation_action(obs), auto_reset=False)
            if bool(step.transition.failure[0]):
                break
            obs = step.observation
    return np.stack(geo), np.stack(obj)


def summarize(res):
    import numpy as np
    comp = sum(r['complete'] for r in res)
    return dict(cases=len(res), complete=int(comp), ok=int(sum(r['ok'] for r in res)),
                ok_mean=float(np.mean([r['ok'] for r in res])),
                steps_median=float(np.median([r['steps'] for r in res])))


def main():
    import numpy as np
    import torch
    import simcore as sc
    import jobs as J
    from dagger import dev_score
    from model import Student, CloudTemplate
    from pool import Pool, StudentRunner
    ap = argparse.ArgumentParser()
    ap.add_argument('--round', type=int, default=None)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--K', type=int, default=12)
    ap.add_argument('--repeats', type=int, default=2, help='extra runs of E1 + E2 multi_start/stress (variance only)')
    ap.add_argument('--smoke', action='store_true', help='plumbing test on the dev nominal case only (no E2/E3)')
    args = ap.parse_args()
    out = HERE / 'eval'
    out.mkdir(exist_ok=True)
    devs = {int(p.stem[1:3]): json.loads(p.read_text())['score'] for p in sorted((HERE / 'rounds').glob('r[0-9][0-9].dev.json'))}
    best = max(devs, key=lambda r: tuple(devs[r]['key'])) if args.round is None else args.round
    log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
    log('dev scores', {r: d['key'] for r, d in devs.items()}, '-> round', best)
    ck = torch.load(HERE / f'rounds/r{best:02d}.student.pt', map_location='cuda', weights_only=False)
    st = Student(CloudTemplate(**ck['template'])).cuda()
    st.load_state_dict(ck['state'])
    st.eval()
    geo, obj = teacher_nominal_sequence()
    replay = dict(geo=torch.as_tensor(geo, device='cuda'), obj=torch.as_tensor(obj, device='cuda'))
    log('teacher nominal sequence', len(obj))
    if args.smoke:
        base = J.dev_jobs()[0]
        jobs = [dict(base, id=5_000_000 + m, mode=mode, max_steps=200) for m, mode in enumerate(J.E3_MODES)]
        pool = Pool(5, 1)
        runner = StudentRunner(st, 5, replay=replay, jobs=jobs)
        res, frames, sec = pool.run(jobs, lambda e: runner(e, 1))
        pool.close()
        for r in res:
            log(r['mode'], r['steps'], r['reason'], r['ok'], round(r['rot_rms'], 2))
        return
    e2 = J.e2_jobs(beta=0.)
    e3 = J.e3_jobs()
    jobs = e2 + e3
    pool = Pool(args.workers, args.K)
    runner = StudentRunner(st, args.workers * args.K, replay=replay, jobs=jobs)
    t0 = time.time()
    res, frames, sec = pool.run(jobs, lambda e: runner(e, args.K), log=log, every=60)
    pool.close()
    strip = lambda rs: [{k: v for k, v in r.items() if k != 'trace'} for r in rs]
    by = {r['id']: r for r in res}
    r2 = [by[j['id']] for j in e2]
    nominal = next(r for r in r2 if r['group'] == 'nominal')
    teacher_cases = json.loads((sc.G / 'artifacts/cube1_gt/evals/gt16_53000/cases.json').read_text())
    groups = {}
    for j in e2:
        g = j['group']
        groups.setdefault(g, [0, 0, 0])
        groups[g][0] += by[j['id']]['complete']
        groups[g][2] += 1
    for c in teacher_cases:
        groups[c['group']][1] += c['complete']
    e3s = {}
    for m, mode in enumerate(J.E3_MODES):
        rs = [by[j['id']] for j in e3 if j['mode'] == mode]
        e3s[mode] = summarize(rs)
    live, fc = e3s['live'], e3s['freeze_cur']
    gate = dict(
        E1=bool(nominal['complete'] and nominal['final_ok']),
        E2=bool(sum(r['complete'] for r in r2) >= int(np.ceil(.85 * 183))),
        E3=bool(fc['complete'] <= live['complete'] / 2 or fc['ok'] <= .75 * live['ok']))
    gate['pass'] = all(gate.values())
    final = dict(round=best, dev=devs[best], frames=frames, sec=round(sec),
                 E1=dict(complete=nominal['complete'], final_ok=nominal['final_ok'], steps=nominal['steps'],
                         ok=nominal['ok'], pos_rms=nominal['pos_rms'], rot_rms=nominal['rot_rms'],
                         onset=nominal['onset'], end_frame=nominal['end_frame']),
                 E2=dict(summarize(r2), teacher_complete=183, threshold=int(np.ceil(.85 * 183)),
                         groups={g: dict(student=v[0], teacher=v[1], cases=v[2]) for g, v in groups.items()}),
                 E3=e3s, gate=gate)
    # Supplementary (not for selection, not for the gate): the same checkpoint re-run on E1 nominal and the E2
    # multi_start / stress groups, to show the run-to-run spread of a single closed-loop evaluation.
    rep_groups = ('nominal', 'multi_start', 'stress')
    base = [j for j in e2 if j['group'] in rep_groups]
    runs = {0: {j['index']: by[j['id']] for j in base}}
    for rep in range(1, args.repeats + 1):
        rj = [dict(j, id=4_000_000 + 10_000 * rep + j['index']) for j in base]
        pool = Pool(args.workers, args.K)
        runner = StudentRunner(st, args.workers * args.K, replay=replay, jobs=rj)
        rr, _, _ = pool.run(rj, lambda e: runner(e, args.K), log=log, every=60)
        pool.close()
        rb = {r['id']: r for r in rr}
        runs[rep] = {j['index']: rb[4_000_000 + 10_000 * rep + j['index']] for j in base}
    variance = {}
    for g in rep_groups:
        idx = [j['index'] for j in base if j['group'] == g]
        comp = [sum(runs[k][i]['complete'] for i in idx) for k in sorted(runs)]
        okm = [float(np.mean([runs[k][i]['ok'] for i in idx])) for k in sorted(runs)]
        flips = sum(len({runs[k][i]['complete'] for k in runs}) > 1 for i in idx)
        variance[g] = dict(cases=len(idx), complete_per_run=comp, ok_mean_per_run=[round(x, 1) for x in okm],
                           complete_mean=float(np.mean(comp)), complete_std=float(np.std(comp, ddof=1)) if len(comp) > 1 else 0.,
                           ok_mean_std=float(np.std(okm, ddof=1)) if len(okm) > 1 else 0., cases_flipping=int(flips))
    final['repeat_variance'] = dict(note='run 0 = the gate run; runs 1..n are extra runs of the same checkpoint',
                                    runs=len(runs), groups=variance)
    (out / 'repeats.json').write_text(json.dumps({k: {i: {kk: vv for kk, vv in r.items() if kk != 'trace'}
                                                      for i, r in v.items()} for k, v in runs.items()}))
    (out / 'final.json').write_text(json.dumps(final, indent=1))
    (out / 'cases.json').write_text(json.dumps(strip(res)))
    (out / 'traces.json').write_text(json.dumps({r['id']: r.get('trace') for r in res}))
    log(json.dumps({k: v for k, v in final.items() if k != 'E2'}, indent=1))
    log('E2', final['E2']['complete'], '/', final['E2']['cases'], json.dumps(final['E2']['groups']))


if __name__ == '__main__':
    main()
