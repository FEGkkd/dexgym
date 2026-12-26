"""Start states for training taken from simulated runs that fell behind: hard_bank.py OUT.npz PLACED.npz GROUP [GROUP...]  (training machine; needs truth.npy, i.e. EXTRA truth=1)

Takes the true state (finger angles, wrists, block) of the exam runs at 6 to 11.5 s where the block is 12 to 40 deg or 15 to 40 mm off its reference and stays in the hands for another 0.2 s,
and where both wrists are within 25 mm and 13 deg of their reference (the policy commands them within 20 mm and 10 deg; from further off training has no legal command and ends the episode at once):
  robot   from 8.1 s on, within 12 deg of the way the block stood in robot run 2026-12-24 13:06 at the same time where that was more than 12 deg off (13:09 is kept for testing)
  behind  all others
and joins them with the hand-placed starts (frame 0) in the shares SHARES=placed,robot,behind. Used by DEXGYM_RESET_BANK / BANK=... BANK_PROB=... in train.sh."""
import json, os, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot

SIM = Path('/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim'); DT = .02; LAG = 9
bundle = np.load('/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy/new1_v_41000_low.npz'); oref, wref = bundle['object_ref'].astype(float), bundle['wrist_ref'].astype(float)
robot = np.load('/DATA/dexgym/wristobs/tmp/rep2/G_cube.npy').astype(float)
KEYS = ('frame', 'q', 'qd', 'wrist', 'wrist_twist', 'obj', 'obj_twist')


def off(cube, frames):
    r = Rot.from_quat(oref[frames, 3:7]); return (r.inv()*Rot.from_quat(cube[:, 3:7])).as_rotvec(degrees=True), 1e3*np.linalg.norm(cube[:, :3]-oref[frames, :3], axis=1)


def twist(p):   # world-frame linear and angular velocity by central differences, (T, ..., 7) -> (T-2, ..., 6)
    a, b = p[:-2], p[2:]; s = a.shape[:-1]
    w = (Rot.from_quat(b[..., 3:].reshape(-1, 4))*Rot.from_quat(a[..., 3:].reshape(-1, 4)).inv()).as_rotvec().reshape(s+(3,))
    return np.concatenate([(b[..., :3]-a[..., :3]), w], -1)/(2*DT)


def main(out, placed, *groups):
    rng = np.random.default_rng(1); rows = {'robot': [], 'behind': []}; runs = 0; i = np.arange(len(robot)); rob, _ = off(robot, np.clip(i-LAG, 0, len(oref)-1)); far = np.linalg.norm(rob, axis=1)
    for g in groups:
        for f in sorted(SIM.glob(g+'/*/truth.npy')):
            t = np.load(f).astype(float); n = len(t); runs += 1
            if n < 320: continue
            k = np.arange(1, n-1); q, w, c, goal = t[:, :40], t[:, 40:54].reshape(-1, 2, 7), t[:, 54:61], t[:, 61].astype(int); assert np.array_equal(goal[60:], np.arange(60, n)-LAG)
            rot, mm = off(c, goal); deg = np.linalg.norm(rot, axis=1); qd = (q[2:]-q[:-2])/(2*DT); wt, ot = twist(w), twist(c); near = np.full(n, 99.); m = min(n, len(rob)); near[:m] = np.linalg.norm(rot[:m]-rob[:m], axis=1)
            far_mm = 1e3*np.linalg.norm(w[..., :3]-wref[goal, :, :3], axis=-1).max(1); far_deg = np.degrees((Rot.from_quat(w[..., 3:].reshape(-1, 4))*Rot.from_quat(wref[goal][..., 3:].reshape(-1, 4)).inv()).magnitude()).reshape(n, 2).max(1)
            good = (far_mm[k] < 25) & (far_deg[k] < 13) & (k >= 300) & (k <= 575) & (k+10 < n) & (deg[k] < 40) & (mm[k] < 40); hard = (deg[k] > 12) | (mm[k] > 15); like = (near[k] < 12) & (k >= 405) & (far[np.minimum(k, len(far)-1)] > 12) & (deg[k] > 10)
            for name, sel in (('robot', good & like), ('behind', good & hard & ~like)):
                for j in k[sel][::3]: rows[name].append((goal[j], q[j], qd[j-1], w[j], wt[j-1], c[j], ot[j-1], deg[j], j/50))
    z = np.load(placed); shares = dict(zip(('placed', 'robot', 'behind'), (float(x) for x in os.environ.get('SHARES', '0.375,0.3125,0.3125').split(',')))); total = 6000; parts = {k: [] for k in KEYS}; info = []
    pick = rng.integers(len(z['frame']), size=int(total*shares['placed']))
    for k in KEYS: parts[k].append(z[k][pick])
    for name in ('robot', 'behind'):
        r = rows[name]; j = rng.integers(len(r), size=int(total*shares[name])) if len(r) < total*shares[name] else rng.permutation(len(r))[:int(total*shares[name])]
        for a, k in enumerate(KEYS): parts[k].append(np.stack([np.asarray(r[x][a]) for x in j]))
        d, s = np.array([r[x][7] for x in j]), np.array([r[x][8] for x in j]); info.append(f'{name}: {len(r)} states found, {len(j)} drawn, off by {np.percentile(d, [10, 50, 90]).round(0).tolist()} deg, at s {np.percentile(s, [10, 50, 90]).round(1).tolist()}')
    bank = {k: np.concatenate(v).astype(z[k].dtype) for k, v in parts.items()}; bank['kind'] = np.repeat([0, 1, 2], [len(parts['frame'][i]) for i in range(3)])
    print(runs, 'runs;', *info, sep='\n  '); print('largest speeds: finger %.1f rad/s, wrist %.2f m/s %.1f rad/s, block %.2f m/s %.1f rad/s (99 %%)' % tuple(np.percentile(np.abs(x), 99) for x in (bank['qd'], bank['wrist_twist'][..., :3], bank['wrist_twist'][..., 3:], bank['obj_twist'][:, :3], bank['obj_twist'][:, 3:])))
    print('same frame of reference: placed block at', bank['obj'][:3, :3].mean(0).round(3).tolist(), 'late block at', bank['obj'][-500:, :3].mean(0).round(3).tolist(), 'reference at 8 s', oref[391, :3].round(3).tolist()); np.savez_compressed(out, **bank)


if __name__ == '__main__': main(*sys.argv[1:])
