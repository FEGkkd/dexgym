"""Random draws of the gaps between robot and simulation, ranges in gaps.json (chris 2026-12-24: added to the simulation without measuring the finger zero).
gap_draw.py replay N SEED OUT.json           gap sets for tmp/rep.sh: the recorded robot commands of six runs
gap_draw.py closed BUNDLE.npz SEEDS          cases for check_sim.py: the policy itself, 4 start poses of the robot runs, groups
  old (errors the training already has), six (plus the six gaps), five (the same draws without the finger zero), zero (only the finger zero), nomask (six without action masking); GROUPS=six,nomask chooses
GAPS=other.json takes other ranges; a range of null leaves that gap out. New groups see the localizer's delay and its everyday errors only (chris: not the rare ones),
and no separate standing finger error: the soft joints and their friction make it."""
import json, os, sys, numpy as np
from pathlib import Path
R = json.loads(Path(os.environ.get('GAPS') or Path(__file__).with_name('gaps.json')).read_text())
BASE_LAG = .01                                   # what the lab's hands lag without extra delay, s


def draw(rng, skip=()):
    """One episode: check_sim options. Every gap uses its own numbers in the stream, so leaving one out keeps the others."""
    u = {k: rng.random(n) for k, n in (('finger_zero_deg', 10), ('joint_friction_deg', 40), ('finger_friction', 11), ('finger_lag_s', 2), ('finger_stiffness', 10))}
    x = {k: R[k][0]+(R[k][1]-R[k][0])*v for k, v in u.items() if R.get(k) and k not in skip}; out = {}
    if 'finger_zero_deg' in x: out['zero'] = np.outer(x['finger_zero_deg'], [1, 0, 1, 1]).ravel().round(2).tolist()          # bending joints of a finger together
    if 'finger_stiffness' in x: out['hkp'] = np.repeat(x['finger_stiffness'], 4).round(3).tolist()                          # the four joints of a finger together
    if R.get('skin') and 'skin' not in skip: out['skin'] = R['skin']                                                         # [impedance at the surface, depth in mm]
    if 'joint_friction_deg' in x: out['hfric'] = x['joint_friction_deg'].round(2).tolist()
    if 'finger_friction' in x: m = x['finger_friction'].round(3).tolist(); out['mu'] = m[10]; out['by_name'] = {f'{h}_finger{f+1}_': [m[5*i+f], 0] for i, h in enumerate('lr') for f in range(5)}
    if R.get('motor_amps') and 'motor_amps' not in skip: out['amps'] = R['motor_amps']
    if 'finger_lag_s' in x: out['hlag'] = np.maximum(x['finger_lag_s']-BASE_LAG, 0).round(3).tolist()
    return out


if __name__ == '__main__':
    if sys.argv[1] == 'replay':
        n, seed = int(sys.argv[2]), int(sys.argv[3]); json.dump({f'g{seed}x{i:03d}': draw(np.random.default_rng([seed, i])) for i in range(n)}, open(sys.argv[4], 'w'))
    else:
        S = dict(r1=[-7, -4, -4, -4, 8, 3.5], r2=[-6.6, -8, -4, -4.6, 8.2, 2.6], r3=[-.5, -1, -4.5, -6.6, 1.2, -9.4], r4=[-1, -1.7, -.2, -3.5, 3.7, -2.9]); old = dict(hbias=1, hlag=.04, spin=1, mu=.5, guard=1); new = dict(hbias=0, mu=.4, guard=1, age_ms=[30, 60], even=1)
        b = dict(noise=1, age_ms=[25, 38], vel=30, slow='fit', cal_mm=4, cal_deg=1.2, bundle=sys.argv[2], size=[49.95, 49.95, 99.87]); N = int(sys.argv[3]); J = []
        others = [k for k in R if k != 'finger_zero_deg']
        for g, skip in (('old', None), ('six', ()), ('five', ('finger_zero_deg',)), ('zero', others), ('nomask', ('action_mask',))):
            if g not in os.environ.get('GROUPS', 'old,six,five,zero').split(','): continue
            for s in range(N if g in ('old', 'six') else N//2 or 1):
                for i, (r, x) in enumerate(S.items()): J.append({**b, **(old if skip is None else {'hlag': .04, **new}), **({} if skip is None else draw(np.random.default_rng([7, s, i]), skip)), **({'mask': R['action_mask']} if skip is not None and R.get('action_mask') and 'action_mask' not in skip else {}), 'name': f'{r}_{g}_{s}', 'seed': 720+10*s+i, 'start': x})
        print(json.dumps(J))
