"""Target-direction diagnostic (12-20, coordinator request after R6): single-step counterfactuals on the Student's own
E1 closed loop (every 10 controls, k >= 20; same states as evalfix CF), scanning the target perturbation size, with
the Teacher at the same states, plus a whole-current-cloud shift control (target fixed).

  target translation  +-5 / +-10 / +-20 mm per axis      (Student: target cloud only; Teacher: goal pose)
  target rotation     +-5 / +-10 deg per axis
  current-cloud shift -d for d = +-5 / +-10 mm per axis  (hands + cube points moved by -d, target untouched; the
                      relative geometry equals a target shift of +d. Student only; compared with the Student's and the
                      Teacher's response to the target shift +d)

usage: ./run.sh cf_scan.py CKPT OUTDIR"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def quat(axis, deg):
    q = np.zeros(4)
    h = np.deg2rad(deg) / 2
    q[axis] = np.sin(h)
    q[3] = np.cos(h)
    return q


def perts():
    out = []  # (name, kind, size, axis, sign, d, q)
    for mm in (5, 10, 20):
        for a in range(3):
            for s in (1, -1):
                d = np.zeros(3)
                d[a] = s * mm / 1000
                out.append((f'tt{mm}{"xyz"[a]}{"+-"[s < 0]}', 'tgt_t', mm, a, s, d, np.array([0, 0, 0, 1.])))
    for deg in (5, 10):
        for a in range(3):
            for s in (1, -1):
                out.append((f'tr{deg}{"xyz"[a]}{"+-"[s < 0]}', 'tgt_r', deg, a, s, np.zeros(3), quat(a, s * deg)))
    for mm in (5, 10):
        for a in range(3):
            for s in (1, -1):
                d = np.zeros(3)
                d[a] = s * mm / 1000  # equivalent target shift; the cloud moves by -d
                out.append((f'cs{mm}{"xyz"[a]}{"+-"[s < 0]}', 'cur_shift', mm, a, s, d, np.array([0, 0, 0, 1.])))
    return out


def main():
    import torch
    from dataclasses import replace
    import simcore as sc
    import pool as P
    import jobs as J
    from pool import StudentRunner
    from evalfix import load_any, apply
    from dexgym.tasks.direct.bimanual_hoi_s0.mdp import observation, next_goal_index, held
    ckpt, outdir = sys.argv[1], Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    st, arch = load_any(ckpt)
    net = sc.teacher()
    job = next(j for j in J.e2_jobs() if j['group'] == 'nominal')
    job = dict(job, id=5_900_000, record=False, truncate=False)
    slot = P.Slot()
    P._reset(slot, job)
    env = slot.env
    geo = sc.HandGeoms(env)
    runner = StudentRunner(st, 1, jobs=[job])
    PS = perts()

    def obs_goal(goal_pose=None):
        s = env._state
        if env.perception is not None:
            s = env.perception.perceive(s, env.perception_state, env.progress.steps)
        goal = env._goal(next_goal_index(env.progress, env.limit(env.progress.cursor)), held(env.progress))
        if goal_pose is not None:
            goal = replace(goal, object_pose=torch.as_tensor(goal_pose)[None])
        return observation(s, goal, env.history, env.batch.gravity(), domain=env.privileged_domain())

    rows, reason, checks = [], None, []
    while reason is None:
        p = P._payload(slot, net, geo)
        if slot.k >= 20 and slot.k % 10 == 0:
            T = lambda v: torch.as_tensor(v)[None, None].cuda()
            x, g, o, gl = T(p['x']), T(p['geo']), T(p['obj']), T(p['goal'])
            h = runner.h[:, 0:1].clone()
            with torch.inference_mode():
                a0 = st(x, g, o, gl, h)[0][0, 0].float().cpu().numpy()
                t0 = net(net.simulation_input(obs_goal()))[0].numpy()
                pc0 = st.template.current(g[:, 0], o[:, 0])
                chk = st(x, g, o, gl, h, cur_override=pc0[:, None])[0][0, 0].float().cpu().numpy()
                checks.append(float(np.abs(chk - a0).max()))
                for name, kind, size, a, s, d, q in PS:
                    r = dict(k=slot.k, pert=name, kind=kind, size=size, axis=a, sign=s)
                    if kind == 'cur_shift':
                        pc = pc0.clone()
                        pc[..., :3] -= torch.as_tensor(d, device=pc.device, dtype=pc.dtype)
                        a1 = st(x, g, o, gl, h, cur_override=pc[:, None])[0][0, 0].float().cpu().numpy()
                        r.update(dS=(a1 - a0).tolist())
                    else:
                        gp = apply(p['goal'], d, q)
                        a1 = st(x, g, o, T(gp), h)[0][0, 0].float().cpu().numpy()
                        t1 = net(net.simulation_input(obs_goal(goal_pose=gp)))[0].numpy()
                        r.update(dS=(a1 - a0).tolist(), dT=(t1 - t0).tolist())
                    rows.append(r)
        act = runner([((0, 0), p)], 1)[(0, 0)]
        reason = P._step(slot, act, {})
    log('scan', arch, reason, slot.k, 'states', len({r['k'] for r in rows}))
    (outdir / 'rows.json').write_text(json.dumps(rows))
    summ = summarise(rows)
    summ['meta'] = dict(ckpt=ckpt, arch=arch, override_identity_maxdiff=max(checks), end=reason, steps=slot.k, states=len({r['k'] for r in rows}))
    (outdir / 'summary.json').write_text(json.dumps(summ, indent=1))
    log('written', outdir / 'summary.json')


def cos(a, b):
    a, b = np.asarray(a), np.asarray(b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan


def summarise(rows):
    by = {(r['k'], r['pert']): r for r in rows}
    ks = sorted({r['k'] for r in rows})
    med = lambda v: float(np.nanmedian(v)) if len(v) else None
    out = {}
    for kind, sizes in (('tgt_t', (5, 10, 20)), ('tgt_r', (5, 10)), ('cur_shift', (5, 10))):
        pre = {'tgt_t': 'tt', 'tgt_r': 'tr', 'cur_shift': 'cs'}[kind]
        for sz in sizes:
            m, pm_s, pm_t, gain, nS, nT, sym_s, sym_t, axis_pm = [], [], [], [], [], [], [], [], {0: [], 1: [], 2: []}
            for k in ks:
                for a, ax in enumerate('xyz'):
                    rp, rm = by[(k, f'{pre}{sz}{ax}+')], by[(k, f'{pre}{sz}{ax}-')]
                    c = cos(rp['dS'], rm['dS'])
                    pm_s.append(c)
                    axis_pm[a].append(c)
                    for r in (rp, rm):
                        nS.append(float(np.linalg.norm(r['dS'])))
                        if 'dT' in r:
                            m.append(cos(r['dS'], r['dT']))
                            nT.append(float(np.linalg.norm(r['dT'])))
                            if np.linalg.norm(r['dT']) > 1e-6:
                                gain.append(float(np.linalg.norm(r['dS']) / np.linalg.norm(r['dT'])))
                        elif kind == 'cur_shift':  # same relative geometry as the target shift +d
                            tt = by[(k, f'tt{sz}{ax}{"+" if r["sign"] > 0 else "-"}')]
                            sym_s.append(cos(r['dS'], tt['dS']))
                            sym_t.append(cos(r['dS'], tt['dT']))
                    if 'dT' in rp:
                        pm_t.append(cos(rp['dT'], rm['dT']))
            out[f'{kind}_{sz}'] = dict(
                n=len(pm_s) * 2, matched_cos=med(m), student_pm_cos=med(pm_s), teacher_pm_cos=med(pm_t),
                student_pm_cos_by_axis={ax: med(axis_pm[a]) for a, ax in enumerate('xyz')}, gain=med(gain),
                student_norm=med(nS), teacher_norm=med(nT), cos_with_student_target_shift=med(sym_s),
                cos_with_teacher_target_shift=med(sym_t))
    return out


if __name__ == '__main__':
    main()
