"""Job lists: training (round 0 demos, DAgger), fixed dev set (selection), E2 = gt_suite 185 (held out), E3."""
import json
from pathlib import Path

import numpy as np

import simcore as sc

HERE = Path(__file__).resolve().parent
KICK_RATE = (.015, .15, 2.5)  # gt16 --object-kicks


def _domain(rng):
    if rng.random() < .3:
        return [float(rng.uniform(.6, 1.4)), float(rng.uniform(.95, 1.05)), float(rng.uniform(.85, 1.15)),
                float(rng.uniform(.8, 1.2))]
    return None


def _perturb(rng, frame, big_p=.5):
    """gt16 levels: object vs hand up to 10 mm / 10 deg w.p. 0.5, else frame-0 start jitter 2 mm / 1 deg w.p. 0.8."""
    if rng.random() < big_p:
        return sc.perturbed_pose(frame, rng, 10., 10.)
    if frame == 0 and rng.random() < .8:
        return sc.perturbed_pose(frame, rng, 2., 1.)
    return None


def round0_jobs(frames, seed):
    """Teacher demonstrations from frame 0 with gt16-level start perturbations; every BANK_EVERY controls the state
    and the preceding 48 recorded frames are banked for later mid-trajectory restarts."""
    rng = np.random.default_rng(seed)
    jobs, planned, jid = [], 0, 0
    while planned < frames:
        hold = int(rng.choice([5, 15, 30, 60])) if rng.random() < .15 else 0
        jobs.append(dict(id=jid, kind='full', beta=1., seed=int(rng.integers(1 << 30)), truncate=True, record=True,
                         bank=True, kick_rate=KICK_RATE if rng.random() < .5 else None, frame=0,
                         pose=_perturb(rng, 0), hold=hold, domain=_domain(rng), max_steps=944 + hold,
                         rigid=[float(rng.uniform(0, 6)), float(rng.uniform(0, 6))] if rng.random() < .2 else None))
        if jobs[-1]['pose'] is not None:
            jobs[-1]['pose'] = [float(v) for v in jobs[-1]['pose']]
        planned += 900
        jid += 1
    return jobs


def dagger_jobs(r, frames, beta, seed, bank, fails, share=(.2, .45, .35), rsi=0., zero_mid=0.):
    """DAgger round: by segment count ~20% from frame 0 (zero GRU state, as deployed), ~45% from banked teacher states
    (GRU warmed on the teacher's recorded 16-48 preceding frames), ~35% from 20-50 controls before the previous round's
    Student failure onsets (GRU warmed on the Student's own recorded frames). bank/fails: lists of snapshot metas."""
    # From round 4 (added after round 3): rsi = share of segments started at a random qualified mid-trajectory
    # frame (reference state, as gt_suite multi_start) with a zero GRU state, max 300 controls, taken from the mid
    # share; zero_mid = fraction of teacher-bank restarts without the GRU warm-up (zero state). Dev showed the
    # Student failing mid-trajectory starts with zero state (dev_multi 3/5), a start type the data never had.
    rng = np.random.default_rng(seed)
    if not fails:
        share = (share[0], share[1] + share[2], 0.)
    share = (share[0], share[1] - rsi, share[2])
    per = share[0] * 944 + (share[1] + rsi) * 300 + share[2] * 200
    n = int(np.ceil(frames / per))
    kinds = ['full'] * int(round(share[0] * n)) + ['focus'] * int(round(share[2] * n)) + ['rsi'] * int(round(rsi * n))
    kinds += ['mid'] * (n - len(kinds))
    st = sc.starts()
    st = st[(st > 0) & (st <= 934 - 60)]
    jobs = []
    for i, kind in enumerate(kinds):
        j = dict(id=r * 1_000_000 + i, kind=kind, beta=beta, seed=int(rng.integers(1 << 30)), truncate=True,
                 record=True, kick_rate=KICK_RATE if rng.random() < .5 else None)
        if kind == 'full':
            hold = int(rng.choice([5, 15, 30, 60])) if rng.random() < .15 else 0
            j.update(frame=0, pose=_perturb(rng, 0), hold=hold, domain=_domain(rng), max_steps=944 + hold,
                     rigid=[float(rng.uniform(0, 6)), float(rng.uniform(0, 6))] if rng.random() < .2 else None)
            if j['pose'] is not None:
                j['pose'] = [float(v) for v in j['pose']]
        elif kind == 'rsi':
            j.update(frame=int(rng.choice(st)), pose=None, hold=0, domain=_domain(rng), max_steps=300)
        else:
            src = bank if kind == 'mid' else fails
            m = src[int(rng.integers(len(src)))]
            j.update(snapref=m['key'], snapround=m['round'], warm_k=int(rng.integers(16, 49)),
                     domain=m.get('domain'), hold=m.get('hold', 0), max_steps=300 if kind == 'mid' else 200)
            if kind == 'mid' and rng.random() < .5:
                v, w = rng.normal(size=(2, 3))
                j['kick0'] = [(v / np.linalg.norm(v) * rng.uniform(0, .1)).tolist(),
                              (w / np.linalg.norm(w) * rng.uniform(0, 2.)).tolist()]
            if kind == 'focus':
                j['kick_rate'] = None
            if kind == 'mid' and rng.random() < zero_mid:
                j['warm_k'] = 0
        jobs.append(j)
    jobs.sort(key=lambda j: -int(j.get('max_steps', 944)))
    return jobs


def _fix(case, jid, **kw):
    c = dict(case)
    c.update(id=jid, beta=0., record=False, truncate=False, trace=True)
    c.update(kw)
    if c.get('pose') is not None:
        c['pose'] = [float(v) for v in c['pose']]
    for k in c.get('kicks', ()):
        k['step'] = int(k['step'])
    return c


def dev_cases():
    """Fixed development set (selection only). Seeds 9101-9103; never the gt_suite seeds."""
    p = HERE / 'dev_cases.json'
    if p.exists():
        return json.loads(p.read_text())
    cases = [dict(group='nominal', frame=0)]
    rng = np.random.default_rng(9101)
    while len(cases) < 7:
        pose = sc.perturbed_pose(0, rng, 6., 6.)
        if pose is not None:
            cases.append(dict(group='dev_offset', frame=0, pose=pose.tolist()))
    rng = np.random.default_rng(9102)
    for i, step in enumerate((150, 300, 519, 650, 710, 800, 400, 600)):
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        if i % 2 == 0:
            k = dict(step=step, linear_m_s=(v * rng.uniform(.08, .15)).tolist(), angular_rad_s=[0., 0., 0.])
        else:
            k = dict(step=step, linear_m_s=[0., 0., 0.], angular_rad_s=(v * rng.uniform(1.5, 3.)).tolist())
        cases.append(dict(group='dev_kick', frame=0, kicks=[k]))
    st = sc.starts()
    for t in (120, 320, 520, 660, 720):
        cases.append(dict(group='dev_multi', frame=int(st[np.argmin(np.abs(st - t))])))
    rng = np.random.default_rng(9103)
    while len(cases) < 24:
        pose = sc.perturbed_pose(0, rng, 4., 4.)
        if pose is None:
            continue
        ks = []
        for step in sorted(rng.choice(np.arange(60, 880), 2, replace=False)):
            v, w = rng.normal(size=(2, 3))
            ks.append(dict(step=int(step), linear_m_s=(v / np.linalg.norm(v) * rng.uniform(.05, .1)).tolist(),
                           angular_rad_s=(w / np.linalg.norm(w) * rng.uniform(1., 2.)).tolist()))
        cases.append(dict(group='dev_stress', frame=0, pose=pose.tolist(), kicks=ks,
                          domain=[float(rng.choice([.7, 1.3])), 1., 1., 1.]))
    p.write_text(json.dumps(cases))
    return cases


def dev_jobs():
    return [_fix(c, 9_000_000 + i) for i, c in enumerate(dev_cases())]


def e2_cases():
    """gt_suite default families (185 cases, gt16@53000 completes 183)."""
    import gt_suite as gs
    fam = ["nominal", "offset", "hold", "corner", "kick", "multi", "offset_hard", "kick_hard", "corner_wide", "stress"]
    cases = gs.build_cases(sc.scene(), fam)
    for i, c in enumerate(cases):
        c['index'] = i
        c['frame'] = int(c.pop('start', 0))
    return cases


def e2_jobs(beta=0.):
    return [_fix(c, 8_000_000 + c['index'], beta=beta) for c in e2_cases()]


E3_GROUPS = ('nominal', 'offset_hard', 'kick_angular_hard')


E3_MODES = ('live', 'freeze_tgt', 'freeze_center', 'freeze_cur', 'replay_cur')


def e3_jobs():
    base = [c for c in e2_cases() if c['group'] in E3_GROUPS]
    jobs = []
    for m, mode in enumerate(E3_MODES):
        jobs += [_fix(c, 7_000_000 + 1000 * m + c['index'], mode=mode) for c in base]
    return jobs
