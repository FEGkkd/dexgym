"""Random draws of the gaps between robot and simulation, ranges in gaps.json (chris 2026-12-24: added to the simulation without measuring the finger zero).
gap_draw.py replay N SEED OUT.json           gap sets for tmp/rep.sh: the recorded robot commands of six runs
gap_draw.py closed BUNDLE.npz SEEDS          cases for check_sim.py: the policy itself, 4 start poses of the robot runs, groups
  old (errors the training already has), six (plus the six gaps), five (the same draws without the finger zero), zero (only the finger zero), nomask (six without action masking); GROUPS=six,nomask chooses
  real (chris 2026-12-24 02:39: the simulation as the robot is): the gaps with the offset measured between the two arms, without action masking (a training disturbance, nothing measured) and without extra late
       commands (the robot sent every 17-23 ms, and the measured lags of fingers and wrists already hold the whole way from command to motion); hard: real plus training's late commands, short losses of the block and masking; noarm: real without the arms' offset
GAPS=other.json takes other ranges; a range of null leaves that gap out. New groups see the localizer's delay and its everyday errors only (chris: not the rare ones),
and no separate standing finger error: the soft joints and their friction make it."""
import json, os, sys, numpy as np
from pathlib import Path
R = json.loads(Path(os.environ.get('GAPS') or Path(__file__).with_name('gaps.json')).read_text())
ARMS = np.array([1., 2.6, 4.2])                   # left minus right hand against the model on the robot, mm, seen in the pictures of 2026-12-23 22:52
BASE_LAG = .01                                   # what the lab's hands lag without extra delay, s


def arms(rng):
    """Where the two arms really stand, [left, right] mm: the measured offset, half to one and a half times as large."""
    d = ARMS*rng.uniform(.5, 1.5)/2; return [d.round(2).tolist(), (-d).round(2).tolist()]


def late(rng):
    """Training's DEXGYM_COMMAND_DELAY: in 45 % of the episodes fingers and wrists each get their commands 0 to 3 controls late."""
    on, f, w = rng.random() < .45, int(rng.integers(4)), int(rng.integers(4)); return [f, w] if on else None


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


def robot(rng, corrected):
    """The robot as measured on 2026-12-24 (measured_hand.json: finger sweeps in the air, finger tips touching each other within a hand and between the hands), with the
    uncertainty of the measurement. corrected: the inference takes the measured finger zeros and the offset between the hands into account, only the uncertainty is left.
    GRIP=2: friction of every finger doubled (0.5 to 1.1). chris measured 0.32 to 0.54 sliding the block; in the replays of the six robot runs the same 20 random robots come
    closer to the robot with the doubled friction in 19 of 20 (mean 34 -> 26 deg, 2026-12-24 05:05), perhaps because the glove's knobs hold the block's edges.
    Not measured: finger strength (0.5 to 1.1 of nominal from own weight and currents) and the softness."""
    M = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'measured_hand.json'))); a = np.array; d = a([-.3, -2.8, -4.3])   # right hand against the left, mm: mean of touches, camera calibration per arm and pictures
    z = (0 if corrected else a(M['zero_deg']))+rng.normal(size=40)*np.minimum(M['zero_sd_deg'], 1.); e = rng.normal(size=(2, 3)); f = (rng.uniform(.25, .55, 11)*float(os.environ.get('GRIP') or 1)).round(3).tolist()
    if os.environ.get('THUMB'):   # THUMB=1: the thumbs keep the measured friction while GRIP multiplies the other fingers (in the pictures of 2026-12-24 13:06 both thumb tips stick out of the gloves)
        for k in (0, 5): f[k] = round(f[k]*float(os.environ['THUMB'])/float(os.environ.get('GRIP') or 1), 3)
    out = dict(zero=z.round(2).tolist(), hkp=np.repeat(rng.uniform(.5, 1.1, 10), 4).round(3).tolist(), hfric=(a(M['friction_deg'])*rng.uniform(.7, 1.4, 40)).round(2).tolist(), skin=R['skin'], amps=R['motor_amps'],
                spring=[(a(M['spring_slope'])*rng.uniform(.7, 1.3, 40)).round(4).tolist(), (a(M['spring_rest_deg'])+rng.normal(size=40)*4).round(1).tolist()], hlag=np.maximum(rng.uniform(.01, .07, 2)-BASE_LAG, 0).round(3).tolist(),
                mu=f[10], by_name={f'{h}_finger{k+1}_': [f[5*i+k], 0] for i, h in enumerate('lr') for k in range(5)}, arm_mm=(e*1.+(0 if corrected else 1)*np.outer([-.5, .5], d)).round(2).tolist())
    if os.environ.get('ARM_ADD'):   # ARM_ADD=0,0,-3.5,0,0,3.5: the hands stand this much further off (left xyz, right xyz, mm) than measured, and the inference does not know it
        out['arm_mm'] = (a(out['arm_mm'])+a([float(x) for x in os.environ['ARM_ADD'].split(',')]).reshape(2, 3)).round(2).tolist()
    if os.environ.get('LITTLE'):   # LITTLE=0.06,15: the glove holds both little fingers back sideways (slope, towards deg), see domain.little_spring; drawn last, the other values stay the same
        k, x = map(float, os.environ['LITTLE'].split(','))
        for i in (17, 37): out['spring'][0][i], out['spring'][1][i] = round(k*rng.uniform(.7, 1.3), 4), round(x+rng.normal()*4, 1)
    return out


if __name__ == '__main__':
    if sys.argv[1] == 'replay':
        n, seed = int(sys.argv[2]), int(sys.argv[3]); json.dump({f'g{seed}x{i:03d}': dict(draw(np.random.default_rng([seed, i])), **({'arm_mm': arms(np.random.default_rng([seed, i, 1]))} if seed >= 2 else {})) for i in range(n)}, open(sys.argv[4], 'w'))   # seed 2 and up: with the arms' offset
    else:
        S = dict(r1=[-7, -4, -4, -4, 8, 3.5], r2=[-6.6, -8, -4, -4.6, 8.2, 2.6], r3=[-.5, -1, -4.5, -6.6, 1.2, -9.4], r4=[-1, -1.7, -.2, -3.5, 3.7, -2.9]); old = dict(hbias=1, hlag=.04, spin=1, mu=.5, guard=1); new = dict(hbias=0, mu=.4, guard=1, age_ms=[30, 60], even=1)
        b = dict(noise=1, age_ms=[25, 38], vel=30, slow='fit', cal_mm=4, cal_deg=1.2, bundle=sys.argv[2], size=[49.95, 49.95, 99.87]); N = int(sys.argv[3]); J = []; Z = int(os.environ.get('SEED0') or 0)   # SEED0=8: the next 8 seeds, i.e. other robots (more than 8 seeds do not fit on one command line)
        others = [k for k in R if k != 'finger_zero_deg']
        for g, skip in (('old', None), ('six', ()), ('five', ('finger_zero_deg',)), ('zero', others), ('nomask', ('action_mask',))):
            if g not in os.environ.get('GROUPS', 'old,six,five,zero').split(','): continue
            for s in range(N if g in ('old', 'six') else N//2 or 1):
                for i, (r, x) in enumerate(S.items()): J.append({**b, **(old if skip is None else {'hlag': .04, **new}), **({} if skip is None else draw(np.random.default_rng([7, s, i]), skip)), **({'mask': R['action_mask']} if skip is not None and R.get('action_mask') and 'action_mask' not in skip else {}), 'name': f'{r}_{g}_{s}', 'seed': 720+10*s+i, 'start': x})
        for g in ('real', 'hard', 'noarm'):
            if g not in os.environ.get('GROUPS', '').split(','): continue
            for s in range(Z, Z+N):
                for i, (r, x) in enumerate(S.items()):
                    e = {**b, 'hlag': .04, **new, 'cal_mm': 2, **draw(np.random.default_rng([7, s, i])), 'arm_mm': arms(np.random.default_rng([8, s, i]))}
                    if g == 'noarm': del e['arm_mm']
                    if g == 'hard': e.update(late=late(np.random.default_rng([9, s, i])), loss=.12, mask=R['action_mask'])
                    J.append(dict(e, name=f'{r}_{g}_{s}', seed=720+10*s+i, start=x))
        for g in ('meas', 'fixed'):                # the measured robot with the inference as it is, and with the measured biases taken out in the inference
            if g not in os.environ.get('GROUPS', '').split(','): continue
            for s in range(Z, Z+N):
                for i, (r, x) in enumerate(S.items()): J.append({**b, **new, 'cal_mm': 2, **robot(np.random.default_rng([21, s, i]), g == 'fixed'), 'name': f'{r}_{g}_{s}', 'seed': 720+10*s+i, 'start': x})
        if 'corr' in os.environ.get('GROUPS', '').split(','):   # as meas, and the real correction code of pose_core.py takes the measured biases out: must come out like fixed
            M = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'measured_hand.json'))); K = dict(zero_deg=M['zero_deg'], hands_mm=[[.15, 1.4, 2.15], [-.15, -1.4, -2.15]], **({'finger_band_deg': float(os.environ['BAND_DEG'])} if os.environ.get('BAND_DEG') else {}))
            for s in range(Z, Z+N):
                for i, (r, x) in enumerate(S.items()): J.append({**b, **new, 'cal_mm': 2, **robot(np.random.default_rng([21, s, i]), False), 'correct': K, 'name': f'{r}_corr_{s}', 'seed': 720+10*s+i, 'start': x})
        J = [{**x, **json.loads(os.environ.get('EXTRA') or '{}')} for x in J]   # EXTRA='{"tors": 0.004}': one more setting of check_sim.py for every run
        print(json.dumps(J))
