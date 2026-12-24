"""Recorded robot runs -> inputs for check_sim.py's `replay`: the commands that were sent, the block's start pose and its track.

    replay_inputs.py OUT_DIR NAME=RUN_DIR:BUNDLE.npz [...]

Writes NAME.npy (commands, one row per control), NAME_cube.npy (block in the reference frame at every control) and starts.json
(start offset in block axes: mm, rotation vector in deg).  One box symmetry per run, chosen at the start.
"""
import json, sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path.home()/'dexgym/tools/pose_policy'))
import pose_core as C

PROFILES = Path.home()/'hoi_ws/calibrations/d435_robot/profiles'


def main(out, *items):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); starts = {}
    for item in items:
        name, rest = item.split('=', 1); run, bundle = rest.rsplit(':', 1); run = Path(run)
        meta = json.loads((run/'meta.json').read_text()); cal = json.loads((PROFILES/meta['calibration']/'calibration.json').read_text())
        b = C.Bundle(Path(bundle)); g = C.Geometry(b, cal); ref = C.mat(b.d['object_ref'][0])
        n = int((np.load(run/'info.npy')[:, 0] > 0).sum()); np.save(out/f'{name}.npy', np.load(run/'cmd.npy')[:n])
        t = np.load(run/'stamps.npy')[:n, 0]-meta['t0']; poses = np.load(run/'poses.npy'); poses = poses[poses[:, 0] != 0]
        x = [g.reference_camera@C.mat(p) for p in poses[:, 2:]]
        sym = [np.block([[np.asarray(s)[:3, :3], np.zeros((3, 1))], [np.zeros((1, 3)), 1]]) for s in C.box_rotations()]
        s = min(sym, key=lambda s: C.angle((C.inv(ref)@x[8]@s)[:3, :3]))
        first = [C.inv(ref)@p@s for p in x[:20]]
        starts[name] = np.median([np.r_[1e3*k[:3, 3], Rot.from_matrix(k[:3, :3]).as_rotvec(degrees=True)] for k in first], 0).round(1).tolist()
        np.save(out/f'{name}_cube.npy', np.array([C.pose7(x[min(np.searchsorted(poses[:, 0], v), len(x)-1)]@s) for v in t]))
        print(name, n, starts[name])
    (out/'starts.json').write_text(json.dumps(starts))


if __name__ == '__main__':
    main(*sys.argv[1:])
