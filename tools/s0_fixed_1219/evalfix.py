"""Same-round comparison evaluation for the fixed-workspace Students (and the R8 run's checkpoints as references), on
the verified CPU harness (pool.py, native MuJoCo, friction 0.22, real-arm model, start hold 10).

parts (comma list):
  E1   E2-nominal case, 3 runs (run 0 + 2 repeats, different job ids, same case)
  E3   23 base cases (nominal 1 + offset_hard 6 + kick_angular_hard 16) x modes: live, freeze_tgt, freeze_center,
       freeze_cur, replay_cur (PLAN E3) + freeze_obj, replay_obj, blind, blind_cur, freeze_tgt_pos, freeze_tgt_rot
  EXT  extrinsic error on the current cloud only (hands + object; 667 inputs and target untouched), fixed per case:
       nominal x {+-3/5/10 mm per axis; +-0.25/0.5/1/2 deg per axis about the assumed camera centre O_CAM; the same
       rotations about the workspace centre c_A}; offset_hard (6) x {+-5 mm, +-1 deg about O_CAM} per axis
  CF   single-step counterfactuals on the Student's own E1 closed loop (every 10 controls, k >= 20): object +-5 mm /
       +-10 deg (current cloud only) and target +-5 mm / +-10 deg (target cloud only); the Teacher's action change at
       the same state with the object observation / the object goal changed (preflight teacher.py convention)
  W06  limited correction: branches from shared stable Teacher snapshots (runs/w06_bank, built once by part SNAP):
       {no push, linear push, angular push} x {live, freeze_obj, freeze_cur}; Teacher branches by part W06T (once)
usage: ./run.sh evalfix.py CKPT OUTDIR PARTS [workers=16] [K=12]"""
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
R8DIR = Path('/home/ubuntu/dexgym/tools/s0_e2e_gt16_s1_1218')
BANK = HERE / 'runs/w06_bank'
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
E3_MODES = ('live', 'freeze_tgt', 'freeze_center', 'freeze_cur', 'replay_cur', 'freeze_obj', 'replay_obj', 'blind',
            'blind_cur', 'freeze_tgt_pos', 'freeze_tgt_rot')
C_A = (0., -.014, -.020)
O_CAM = (0., -.60, .45)  # ASSUMED camera optical centre in W (no reliable D435 extrinsic in W yet): ~0.75 m from c_A


def load_any(path):
    import torch
    ck = torch.load(path, map_location='cuda', weights_only=False)
    if 'arch' in ck:
        from model import load_student
        return load_student(path)[0], ck['arch']
    spec = importlib.util.spec_from_file_location('model_r8', R8DIR / 'model.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    st = m.Student(m.CloudTemplate(**ck['template'])).cuda()
    st.load_state_dict(ck['state'])
    st.eval()
    st.cur.to(memory_format=torch.channels_last_3d)
    st.tgt.to(memory_format=torch.channels_last_3d)
    return st, 'R8'


def strip(rs):
    return [{k: v for k, v in r.items() if k != 'trace'} for r in rs]


def ext_modes():
    out = []
    for ax in range(3):
        for sgn in (1, -1):
            for mm in (3, 5, 10):
                t = [0., 0., 0.]
                t[ax] = sgn * mm / 1000
                out.append((f't{"xyz"[ax]}{"+" if sgn > 0 else "-"}{mm}mm', t, [0, 0, 0], C_A))
            for deg in (.25, .5, 1., 2.):
                r = [0., 0., 0.]
                r[ax] = sgn * deg
                out.append((f'r{"xyz"[ax]}{"+" if sgn > 0 else "-"}{deg}deg@cam', [0, 0, 0], r, O_CAM))
                out.append((f'r{"xyz"[ax]}{"+" if sgn > 0 else "-"}{deg}deg@cA', [0, 0, 0], r, C_A))
    return out


def ext_str(t, r, o):
    return 'ext:' + ','.join(f'{v:.6g}' for v in list(t) + list(r) + list(o))


# ------------------------------------------------------------------------------------------------ W06 bank
def build_bank(W, K):
    """Teacher closed loops (nominal + 5 start offsets of 4 mm / 4 deg, no kicks, nominal domain), banking the state
    and the 48 preceding recorded frames every 40 controls. Kept: snapshots whose 10 preceding controls are all in
    band (<= 10 mm, <= 15 deg) and whose reference cursor lies in [40, 780] (150 controls fit before the end)."""
    import jobs as J
    import simcore as sc
    from pool import Pool
    BANK.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(9301)
    poses = [None]
    while len(poses) < 6:
        p = sc.perturbed_pose(0, rng, 4., 4.)
        if p is not None:
            poses.append([float(v) for v in p])
    jobs = [dict(id=6_100_000 + i, kind='bankrun', beta=1., seed=9301 + i, truncate=False, record=True, bank=True,
                 kick_rate=None, frame=0, pose=p, hold=0, domain=None, max_steps=954) for i, p in enumerate(poses)]
    pool = Pool(min(W, len(jobs)), 1)
    res, fr, sec = pool.run(jobs, None, log=log, every=60)
    pool.flush(BANK / 'shard')
    pool.close()
    snaps = {}
    for f in sorted(BANK.glob('shard.*.snaps.pkl')):
        with open(f, 'rb') as fp:
            snaps.update(pickle.load(fp))
    keep = []
    for r in res:
        for s in r['saved']:
            stash, rows = snaps[tuple(s['key'])]
            last = rows[-10:]
            stable = len(last) == 10 and all(x[9] <= 10 and x[10] <= 15 for x in last)
            if stable and 40 <= s['cursor'] <= 780:
                keep.append(dict(key=s['key'], cursor=s['cursor'], run=r['id'] - 6_100_000))
    keep.sort(key=lambda m: (m['run'], m['cursor']))
    (BANK / 'bank.json').write_text(json.dumps(dict(runs=strip(res), keep=keep, poses=poses)))
    log('W06 bank', len(keep), 'stable snapshots of', sum(len(r['saved']) for r in res), f'{sec:.0f}s')


def w06_jobs(student=True):
    meta = json.loads((BANK / 'bank.json').read_text())
    snaps = {}
    for f in sorted(BANK.glob('shard.*.snaps.pkl')):
        with open(f, 'rb') as fp:
            snaps.update(pickle.load(fp))
    jobs = []
    for i, m in enumerate(meta['keep']):
        rng = np.random.default_rng(9401 + i)
        v, w = rng.normal(size=(2, 3))
        # sustained pushes: the same impulse after each of the first n controls (E2 hard magnitudes 0.2 m/s / 4
        # rad/s). A single 0.08-0.4 m/s or 1.5-8 rad/s impulse moved the firmly held cube < 1 mm / 1 deg (tried
        # first); with 10-25 repeats the Teacher leaves the band in 2-18 of 21 probe snapshots (push_probe).
        v, w = v / np.linalg.norm(v), w / np.linalg.norm(w)
        rep = lambda lin, ang, n: [dict(step=k, linear_m_s=(v * lin).tolist(), angular_rad_s=(w * ang).tolist())
                                   for k in range(1, n + 1)]
        kicks = dict(none=None, lin10=rep(.2, 0., 10), ang10=rep(0., 4., 10), ang25=rep(0., 4., 25))
        stash, rows = snaps[tuple(m['key'])]
        modes = ('live', 'freeze_obj', 'freeze_cur') if student else ('teacher',)
        for kn, kick in kicks.items():
            for mode in modes:
                j = dict(id=6_200_000 + 100 * i + 10 * list(kicks).index(kn) + modes.index(mode), kind='w06',
                         snap=i, cursor=m['cursor'], push=kn, mode=mode if student else 'live',
                         beta=0. if student else 1., seed=9500 + i, truncate=False, record=False, trace=True,
                         kick_rate=None, hold=0, domain=None, max_steps=150, snapdata=(stash, rows[-32:]))
                if kick is not None:
                    j['kicks'] = kick
                jobs.append(j)
    return jobs


def w06_summary(res):
    """Pairs per (snapshot, push): new error over the first 50 controls relative to the matching no-push branch."""
    by = {(r['snap'], r['push'], r['mode']): r for r in res}
    modes = sorted({r['mode'] for r in res})
    out = {}

    def tr(r, key):
        return np.asarray(r['trace'][key], float)

    def recov(r):
        p, q = tr(r, 'pos'), tr(r, 'rot')
        bad = (p > 10) | (q > 15)
        if not bad.any():
            return 'never_out'
        first = int(np.argmax(bad))
        run = 0
        for x in bad[first:]:
            run = run + 1 if not x else 0
            if run >= 10:
                return 'recovered'
        return 'terminated' if r['reason'] not in ('cap', 'end') else ('short' if len(p) < 150 else 'not_recovered')

    for push in sorted({r['push'] for r in res} - {'none'}):
        o = {}
        for mode in modes:
            d_pos, d_rot, rec = [], [], {}
            for s in sorted({r['snap'] for r in res}):
                a, b = by.get((s, push, mode)), by.get((s, 'none', mode))
                if a is None or b is None:
                    continue
                n = min(50, len(a['trace']['pos']), len(b['trace']['pos']))
                d_pos.append(float((tr(a, 'pos')[:n] - tr(b, 'pos')[:n]).mean()) if n else np.nan)
                d_rot.append(float((tr(a, 'rot')[:n] - tr(b, 'rot')[:n]).mean()) if n else np.nan)
                k = recov(a)
                rec[k] = rec.get(k, 0) + 1
            o[mode] = dict(n=len(d_pos), new_pos_mm_median=float(np.nanmedian(d_pos)) if d_pos else None,
                           new_rot_deg_median=float(np.nanmedian(d_rot)) if d_rot else None, recovery=rec,
                           d_pos=d_pos, d_rot=d_rot)
        for frozen in ('freeze_obj', 'freeze_cur'):
            if frozen in o and 'live' in o:
                ip = np.asarray(o[frozen]['d_pos']) - np.asarray(o['live']['d_pos'])
                ir = np.asarray(o[frozen]['d_rot']) - np.asarray(o['live']['d_rot'])
                o[f'gain_live_vs_{frozen}'] = dict(pos_improved=int((ip > 0).sum()), rot_improved=int((ir > 0).sum()),
                                                   n=int(len(ip)), pos_median=float(np.nanmedian(ip)),
                                                   rot_median=float(np.nanmedian(ir)))
        nop = {}
        for mode in modes:
            rs = [by[(s, 'none', mode)] for s in sorted({r['snap'] for r in res}) if (s, 'none', mode) in by]
            nop[mode] = dict(n=len(rs), out_of_band=sum(recov(r) != 'never_out' for r in rs),
                             terminated=sum(r['reason'] not in ('cap', 'end') for r in rs))
        o['no_push'] = nop
        out[push] = o
    return out


# ------------------------------------------------------------------------------------------------ CF
def quat_mul(a, b):  # xyzw
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def perturbations():
    out = []
    for a, ax in enumerate('xyz'):
        for sgn in (1, -1):
            d = np.zeros(3)
            d[a] = sgn * .005
            out.append((f't{ax}{"+" if sgn > 0 else "-"}', d, np.array([0, 0, 0, 1.])))
    for a, ax in enumerate('xyz'):
        for sgn in (1, -1):
            h = np.deg2rad(10) / 2 * sgn
            q = np.zeros(4)
            q[a] = np.sin(h)
            q[3] = np.cos(h)
            out.append((f'r{ax}{"+" if sgn > 0 else "-"}', np.zeros(3), q))
    return out


def apply(pose, d, q):
    p = np.asarray(pose, np.float64).copy()
    p[:3] += d
    p[3:] = quat_mul(q, p[3:])
    p[3:] /= np.linalg.norm(p[3:])
    return p.astype(np.float32)


def counterfactual(st):
    import torch
    from dataclasses import replace
    import simcore as sc
    import pool as P
    import jobs as J
    from pool import StudentRunner
    from dexgym.tasks.direct.bimanual_hoi_s0.mdp import observation, next_goal_index, held
    net = sc.teacher()
    job = next(j for j in J.e2_jobs() if j['group'] == 'nominal')
    job = dict(job, id=5_900_000, record=False, truncate=False)
    slot = P.Slot()
    P._reset(slot, job)
    env = slot.env
    geo = sc.HandGeoms(env)
    runner = StudentRunner(st, 1, jobs=[job])
    perts = perturbations()

    def obs_mod(obj_pose=None, goal_pose=None):
        s = env._state
        if env.perception is not None:
            s = env.perception.perceive(s, env.perception_state, env.progress.steps)
        if obj_pose is not None:  # the current object pose and the matching newest history entries
            pt = torch.as_tensor(obj_pose)[None]
            hist = s.object_history
            if hist is not None:
                hist = hist.clone()
                same = (hist - s.object_pose[:, None]).abs().amax(-1) < 1e-6
                hist[same] = pt.expand(int(same.sum()), 7)
            s = replace(s, object_pose=pt, object_history=hist)
        goal = env._goal(next_goal_index(env.progress, env.limit(env.progress.cursor)), held(env.progress))
        if goal_pose is not None:  # single-step goal change, goal twist unchanged (preflight teacher.py)
            goal = replace(goal, object_pose=torch.as_tensor(goal_pose)[None])
        return observation(s, goal, env.history, env.batch.gravity(), domain=env.privileged_domain())

    rows = []
    reason = None
    checks = []
    while reason is None:
        p = P._payload(slot, net, geo)
        if slot.k >= 20 and slot.k % 10 == 0:
            T = lambda v: torch.as_tensor(v)[None, None].cuda()
            x, g, o, gl = T(p['x']), T(p['geo']), T(p['obj']), T(p['goal'])
            h = runner.h[:, 0:1].clone()
            pose0 = env._state.object_pose[0].numpy()
            goal0 = p['goal']
            with torch.inference_mode():
                a0 = st(x, g, o, gl, h)[0][0, 0].float().cpu().numpy()
                t0 = net(net.simulation_input(obs_mod()))[0].numpy()
                checks.append(float(np.abs(t0 - slot.a_t).max()))
                for name, d, q in perts:
                    a1 = st(x, g, T(apply(p['obj'], d, q)), gl, h)[0][0, 0].float().cpu().numpy()
                    t1 = net(net.simulation_input(obs_mod(obj_pose=apply(pose0, d, q))))[0].numpy()
                    a2 = st(x, g, o, T(apply(goal0, d, q)), h)[0][0, 0].float().cpu().numpy()
                    t2 = net(net.simulation_input(obs_mod(goal_pose=apply(goal0, d, q))))[0].numpy()
                    rows.append(dict(k=slot.k, cursor=int(env.progress.cursor[0]), pert=name,
                                     dS_obj=(a1 - a0).tolist(), dT_obj=(t1 - t0).tolist(),
                                     dS_tgt=(a2 - a0).tolist(), dT_tgt=(t2 - t0).tolist(), a0=a0.tolist()))
        a = runner([((0, 0), p)], 1)[(0, 0)]
        reason = P._step(slot, a, {})
    log('counterfactual nominal', reason, slot.k, len(rows), 'teacher recompute maxdiff', max(checks))
    return rows, dict(reason=reason, steps=slot.k, teacher_recompute_maxdiff=max(checks))


def cf_summary(rows):
    def cos(a, b):
        a, b = np.asarray(a), np.asarray(b)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan

    out = {}
    names = [n for n, _, _ in perturbations()]
    ks = sorted({r['k'] for r in rows})
    by = {(r['k'], r['pert']): r for r in rows}
    for src in ('obj', 'tgt'):
        for kind in ('t', 'r'):
            nm = [n for n in names if n[0] == kind]
            matched, mism, gain, pm_s, pm_t, rel = [], [], [], [], [], []
            for k in ks:
                for n in nm:
                    r = by[(k, n)]
                    dS, dT = r[f'dS_{src}'], r[f'dT_{src}']
                    matched.append(cos(dS, dT))
                    for m in nm:
                        if m != n:
                            mism.append(cos(dS, by[(k, m)][f'dT_{src}']))
                    if np.linalg.norm(dT) > 1e-6:
                        gain.append(float(np.linalg.norm(dS) / np.linalg.norm(dT)))
                    rel.append(float(np.linalg.norm(dS) / max(np.linalg.norm(r['a0']), 1e-9)))
                for ax in 'xyz':
                    rp, rm = by[(k, f'{kind}{ax}+')], by[(k, f'{kind}{ax}-')]
                    pm_s.append(cos(rp[f'dS_{src}'], rm[f'dS_{src}']))
                    pm_t.append(cos(rp[f'dT_{src}'], rm[f'dT_{src}']))
            out[f'{src}_{"trans5mm" if kind == "t" else "rot10deg"}'] = dict(
                n=len(matched), matched_cos_median=float(np.nanmedian(matched)),
                mismatched_cos_median=float(np.nanmedian(mism)), gain_median=float(np.nanmedian(gain)),
                student_pm_cos_median=float(np.nanmedian(pm_s)), teacher_pm_cos_median=float(np.nanmedian(pm_t)),
                student_rel_change_median=float(np.nanmedian(rel)))
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    import torch
    import jobs as J
    from pool import Pool, StudentRunner
    from evaluate import teacher_nominal_sequence
    torch.backends.cudnn.benchmark = True
    ckpt, outdir, parts = sys.argv[1], Path(sys.argv[2]), sys.argv[3].split(',')
    if not outdir.is_absolute():
        outdir = HERE / outdir
    W = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    outdir.mkdir(parents=True, exist_ok=True)
    if 'SNAP' in parts:
        build_bank(W, K)
        return
    if 'W06T' in parts:
        jobs = w06_jobs(student=False)
        pool = Pool(W, K)
        res, fr, sec = pool.run(jobs, None, log=log, every=120)
        pool.close()
        for r, j in zip(sorted(res, key=lambda r: r['id']), sorted(jobs, key=lambda j: j['id'])):
            r.update(snap=j['snap'], push=j['push'], mode='teacher', cursor=j['cursor'])
        (BANK / 'teacher_w06.json').write_text(json.dumps(res))
        log('W06 teacher', len(res), f'{sec:.0f}s')
        return
    st, arch = load_any(ckpt)
    meta = dict(ckpt=str(ckpt), arch=arch, time=time.strftime('%Y-%m-%d %H:%M:%S'), O_CAM=O_CAM, C_A=C_A,
                workers=W, K=K)
    geo, obj = teacher_nominal_sequence()
    replay = dict(geo=torch.as_tensor(geo, device='cuda'), obj=torch.as_tensor(obj, device='cuda'))
    e2 = J.e2_jobs(beta=0.)
    base = [j for j in e2 if j['group'] in J.E3_GROUPS]
    nominal = next(j for j in e2 if j['group'] == 'nominal')
    hard = [j for j in e2 if j['group'] == 'offset_hard']
    jobs = []
    if 'E1' in parts:
        jobs += [dict(nominal, id=3_000_000 + rep, part='E1', rep=rep) for rep in range(3)]
    if 'E3' in parts:
        for m, mode in enumerate(E3_MODES):
            jobs += [dict(j, id=3_100_000 + 1000 * m + j['index'], mode=mode, part='E3') for j in base]
    if 'EXT' in parts:
        for e, (name, t, r, o) in enumerate(ext_modes()):
            jobs.append(dict(nominal, id=3_300_000 + e, mode=ext_str(t, r, o), part='EXT', ext=name))
        sub = [(n, t, r, o) for n, t, r, o in ext_modes() if n.endswith(('5mm', '1.0deg@cam'))]
        for e, (name, t, r, o) in enumerate(sub):
            for j in hard:
                jobs.append(dict(j, id=3_400_000 + 1000 * e + j['index'], mode=ext_str(t, r, o), part='EXT_hard',
                                 ext=name))
    if 'W06' in parts:
        for j in w06_jobs(student=True):
            j['part'] = 'W06'
            jobs.append(j)
    results = {}
    if jobs:
        pool = Pool(W, K)
        runner = StudentRunner(st, W * K, replay=replay, jobs=jobs)
        res, frames, sec = pool.run(jobs, lambda e: runner(e, K), log=log, every=120)
        pool.close()
        jm = {j['id']: j for j in jobs}
        for r in res:
            j = jm[r['id']]
            for k in ('part', 'rep', 'ext', 'snap', 'push', 'cursor', 'index'):
                if k in j:
                    r[k] = j[k]
            r['group'] = j.get('group', r.get('group'))
        meta.update(frames=frames, sec=round(sec))
        log('rollouts', len(res), frames, f'{sec:.0f}s')
        (outdir / f"rollouts_{'_'.join(parts)}.json").write_text(json.dumps(res))
        results = res
    summ = dict(meta=meta)
    pick = lambda part: [r for r in results if r.get('part') == part]
    if 'E1' in parts:
        summ['E1'] = [dict(rep=r['rep'], complete=r['complete'], final_ok=r['final_ok'], steps=r['steps'], ok=r['ok'],
                           pos_rms=r['pos_rms'], rot_rms=r['rot_rms'], onset=r['onset']) for r in
                      sorted(pick('E1'), key=lambda r: r['rep'])]
    if 'E3' in parts:
        e3 = {}
        for mode in E3_MODES:
            rs = [r for r in pick('E3') if r['mode'] == mode]
            e3[mode] = dict(cases=len(rs), complete=int(sum(r['complete'] for r in rs)),
                            ok=int(sum(r['ok'] for r in rs)),
                            by_group={g: int(sum(r['complete'] for r in rs if r['group'] == g)) for g in J.E3_GROUPS})
        live, fc = e3['live'], e3['freeze_cur']
        e3['gate'] = dict(halved=bool(fc['complete'] <= live['complete'] / 2), ok_drop=bool(fc['ok'] <= .75 * live['ok']),
                          ok_drop_frac=round(1 - fc['ok'] / max(1, live['ok']), 3))
        e3['gate']['pass'] = e3['gate']['halved'] or e3['gate']['ok_drop']
        summ['E3'] = e3
    if 'EXT' in parts:
        summ['EXT'] = {r['ext']: dict(complete=r['complete'], steps=r['steps'], ok=r['ok'],
                                      pos_rms=r['pos_rms'], rot_rms=r['rot_rms']) for r in pick('EXT')}
        hd = {}
        for r in pick('EXT_hard'):
            d = hd.setdefault(r['ext'], dict(cases=0, complete=0, ok=0))
            d['cases'] += 1
            d['complete'] += int(r['complete'])
            d['ok'] += r['ok']
        summ['EXT_hard'] = hd
    if 'W06' in parts:
        rs = pick('W06')
        tf = BANK / 'teacher_w06.json'
        if tf.exists():
            rs = rs + json.loads(tf.read_text())
        summ['W06'] = w06_summary(rs)
    if 'CF' in parts:
        rows, info = counterfactual(st)
        (outdir / 'counterfactual.json').write_text(json.dumps(rows))
        summ['CF'] = dict(info, **cf_summary(rows))
    old = json.loads((outdir / 'summary.json').read_text()) if (outdir / 'summary.json').exists() else {}
    old.update(summ)
    (outdir / 'summary.json').write_text(json.dumps(old, indent=1))
    log('summary written', outdir / 'summary.json')


if __name__ == '__main__':
    main()
