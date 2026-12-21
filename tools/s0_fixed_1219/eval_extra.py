"""Supplementary diagnostics for the final round-8 evaluation (NOT part of the PLAN gate; E2 cases reused only after the
official E1/E2/E3 run). Writes eval/extra_*.json.

A. Teacher gt16@53000 on the same E2 185 jobs (same harness, seeds, perturbations), traces kept -> paired comparison.
B. Ablation switches on the E2 kick_linear / kick_angular / kick_linear_hard / stress groups (the PLAN E3 only covers
   nominal / offset_hard / kick_angular_hard): freeze_tgt, freeze_center, freeze_cur, replay_cur, blind (both grids
   empty), blind_cur (current grid empty); and blind / blind_cur on the E3 base cases.
C. Counterfactual on the Student's own E1 nominal closed loop: every 10 controls (k >= 20), the observed object pose
   is displaced by a known amount (+-5 mm along x/y/z, +-10 deg about x/y/z, world axes, about the cube centre) for
   that single control. Student: only the current cloud changes (same GRU state, same 667 inputs). Teacher: only
   the current object-pose observation changes (its other inputs unchanged). Compare the action changes dS and dT.
usage: ./run.sh eval_extra.py [workers=10] [K=12] [parts=ABC]"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
SUPP_GROUPS = ('kick_linear', 'kick_angular', 'kick_linear_hard', 'stress')
SUPP_MODES = ('freeze_tgt', 'freeze_center', 'freeze_cur', 'replay_cur', 'blind', 'blind_cur')
E3_EXTRA_MODES = ('blind', 'blind_cur')


def strip(rs):
    return [{k: v for k, v in r.items()} for r in rs]


def quat_mul(a, b):  # xyzw
    import numpy as np
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def perturbations():
    import numpy as np
    out = []
    for a, ax in enumerate('xyz'):
        for sgn in (1, -1):
            d = np.zeros(3)
            d[a] = sgn * .005
            out.append((f't{ax}{"+" if sgn > 0 else "-"}5mm', d, np.array([0, 0, 0, 1.])))
    for a, ax in enumerate('xyz'):
        for sgn in (1, -1):
            h = np.deg2rad(10) / 2 * sgn
            q = np.zeros(4)
            q[a] = np.sin(h)
            q[3] = np.cos(h)
            out.append((f'r{ax}{"+" if sgn > 0 else "-"}10deg', np.zeros(3), q))
    return out


def apply(pose, d, q):
    import numpy as np
    p = np.asarray(pose, np.float64).copy()
    p[:3] += d
    p[3:] = quat_mul(q, p[3:])
    p[3:] /= np.linalg.norm(p[3:])
    return p.astype(np.float32)


def counterfactual(st):
    import numpy as np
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

    def obs_pose(pose):
        # same path as env._observation(); the current object pose (and the matching newest entry of the measured
        # pose history) is replaced, older history entries are kept: a single-control jump of the observed pose
        s = env._state
        if env.perception is not None:
            s = env.perception.perceive(s, env.perception_state, env.progress.steps)
        pt = torch.as_tensor(pose)[None]
        hist = s.object_history
        if hist is not None:
            hist = hist.clone()
            same = (hist - s.object_pose[:, None]).abs().amax(-1) < 1e-6
            hist[same] = pt.expand(int(same.sum()), 7)
        s = replace(s, object_pose=pt, object_history=hist)
        goal = env._goal(next_goal_index(env.progress, env.limit(env.progress.cursor)), held(env.progress))
        return observation(s, goal, env.history, env.batch.gravity(), domain=env.privileged_domain())

    rows = []
    reason = None
    while reason is None:
        p = P._payload(slot, net, geo)
        if slot.k >= 20 and slot.k % 10 == 0:
            T = lambda v: torch.as_tensor(v)[None, None].cuda()
            x, g, o, gl = T(p['x']), T(p['geo']), T(p['obj']), T(p['goal'])
            h = runner.h[:, 0:1].clone()
            pose0 = env._state.object_pose[0].numpy()
            with torch.inference_mode():
                a0 = st(x, g, o, gl, h)[0][0, 0].float().cpu().numpy()
                t0 = net(net.simulation_input(obs_pose(pose0)))[0].numpy()
                err0 = float(np.abs(t0 - slot.a_t).max())
                if slot.k < 60 or slot.k % 200 == 0:
                    log("teacher recompute maxdiff", slot.k, err0)
                for name, d, q in perts:
                    a1 = st(x, g, T(apply(p['obj'], d, q)), gl, h)[0][0, 0].float().cpu().numpy()
                    t1 = net(net.simulation_input(obs_pose(apply(pose0, d, q))))[0].numpy()
                    rows.append(dict(k=slot.k, cursor=int(p.get('cursor', env.progress.cursor[0])), pert=name,
                                     dS=(a1 - a0).tolist(), dT=(t1 - t0).tolist()))
        a = runner([((0, 0), p)], 1)[(0, 0)]
        reason = P._step(slot, a, {})
    log('counterfactual nominal', reason, slot.k, len(rows))
    return rows


def main():
    import numpy as np
    import torch
    import jobs as J
    from model import Student, CloudTemplate
    from pool import Pool, StudentRunner
    from evaluate import teacher_nominal_sequence
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    parts = sys.argv[3] if len(sys.argv) > 3 else 'ABC'
    out = HERE / 'eval'
    ck = torch.load(HERE / 'rounds/r08.student.pt', map_location='cuda', weights_only=False)
    st = Student(CloudTemplate(**ck['template'])).cuda()
    st.load_state_dict(ck['state'])
    st.eval()
    e2 = J.e2_jobs(beta=0.)
    if 'A' in parts:
        tj = [dict(j, id=8_500_000 + j['index'], beta=1.) for j in e2]
        pool = Pool(W, K)
        res, fr, sec = pool.run(tj, None, log=log, every=120)
        pool.close()
        log('A teacher E2', sum(r['complete'] for r in res), '/', len(res), f'{sec:.0f}s')
        (out / 'extra_teacher_e2.json').write_text(json.dumps(res))
    if 'B' in parts:
        geo, obj = teacher_nominal_sequence()
        replay = dict(geo=torch.as_tensor(geo, device='cuda'), obj=torch.as_tensor(obj, device='cuda'))
        base = [j for j in e2 if j['group'] in SUPP_GROUPS]
        e3b = [j for j in e2 if j['group'] in J.E3_GROUPS]
        jobs = []
        for m, mode in enumerate(SUPP_MODES):
            jobs += [dict(j, id=7_500_000 + 1000 * m + j['index'], mode=mode) for j in base]
        for m, mode in enumerate(E3_EXTRA_MODES):
            jobs += [dict(j, id=7_600_000 + 1000 * m + j['index'], mode=mode) for j in e3b]
        pool = Pool(W, K)
        runner = StudentRunner(st, W * K, replay=replay, jobs=jobs)
        res, fr, sec = pool.run(jobs, lambda e: runner(e, K), log=log, every=120)
        pool.close()
        log('B ablations', len(res), f'{sec:.0f}s')
        (out / 'extra_ablation.json').write_text(json.dumps(res))
    if 'C' in parts:
        rows = counterfactual(st)
        (out / 'extra_counterfactual.json').write_text(json.dumps(rows))
    log('done')


if __name__ == '__main__':
    main()
