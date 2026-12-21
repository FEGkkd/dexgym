"""Usage: ./cpu.sh prepare_surface.py. Prepare and verify the local templates."""
from pathlib import Path
import sys
import json
import argparse

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent/'s0_fixed_1219')]

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
import simcore as sc
from surfaces import LabScene, build


def check_placement(src, lab, W):
    """Cross-check geom-based reconstruction against direct body FK at reset."""
    env = sc.make_env()
    sc.reset(env, 0)
    geo = sc.HandGeoms(env)(env)
    obj = env._state.object_pose[0].numpy().copy()
    source = env.batch.physics.data[0]
    s = LabScene(src, lab, W)
    m, d = s.model, s.data
    p0, R0 = d.geom_xpos.copy(), d.geom_xmat.reshape(-1, 3, 3).copy()
    s.set(geo, obj)
    # This path uses source body frames, never source geom offsets.
    errors = []
    for g in s.gids:
        name = m.body(m.geom_bodyid[g]).name
        if s.is_extra[g]:
            name = dict(L='l_wrist', R='r_wrist')[name[-1]]
        b = m.body(name).id
        sb = src.body(dict(l_wrist='left_wrist', r_wrist='right_wrist').get(name, name)).id
        p = W[:3, :3] @ source.xpos[sb] + W[:3, 3]
        R = W[:3, :3] @ source.xmat[sb].reshape(3, 3) @ d.xmat[b].reshape(3, 3).T
        errors.append((np.linalg.norm(p + R @ (p0[g] - d.xpos[b]) - d.geom_xpos[g]),
                       np.max(np.abs(R @ R0[g] - d.geom_xmat[g].reshape(3, 3)))))
    errors.append((np.linalg.norm(W[:3, :3] @ obj[:3] + W[:3, 3] - d.geom_xpos[s.cube]),
                   np.max(np.abs(W[:3, :3] @ Rotation.from_quat(obj[3:]).as_matrix()
                                 - d.geom_xmat[s.cube].reshape(3, 3)))))
    pos, mat = np.max(errors, axis=0)
    if pos > 1.e-6 or mat > 2.e-6:
        raise RuntimeError(f'Lab frame mismatch: {pos} m, {mat} matrix entry')
    return dict(lab_components_checked=len(errors), fp32_fk_max_mm=float(pos*1000),
                fp32_fk_max_matrix_entry=float(mat))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hand', type=int, default=8000)
    parser.add_argument('--box', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=1220)
    parser.add_argument('--name', default='surfaces')
    args = parser.parse_args()
    src = sc.scene()[1]
    lab = here.parent/'s0_sim2sim_lab_20261218/lab.xml'
    cal = json.loads((here.parent/'s0_d435_1218/d435.json').read_text())
    result = check_placement(src, lab, np.array(cal['world_from_reference']))
    out = build(src, lab, args.hand, args.box, args.seed)
    mask = out['idx'] == 54
    assert np.isfinite(out['xyz']).all() and np.isfinite(out['normal']).all()
    assert len(np.unique(out['idx'])) == 55 and mask.sum() == args.box
    assert (out['rgb'] >= 0).all() and (out['rgb'] <= 1).all()
    normals = out['normal'][mask]
    assert (np.einsum('ij,ij->i', normals, out['xyz'][mask]) > 0).all()
    result.update(hand=int((~mask).sum()), extra=int(out['extra'].sum()), box=int(mask.sum()),
                  box_normals=len(np.unique(normals, axis=0)), seed=args.seed,
                  unit_normal_max_error=float(np.abs(np.linalg.norm(out['normal'], axis=1)-1).max()))
    target = here/'checks'
    target.mkdir(exist_ok=True)
    np.savez(target/(args.name+'.npz'), **out)
    (target/(args.name+'.json')).write_text(json.dumps(result, indent=2)+'\n')
    print(result)


if __name__ == '__main__':
    main()
