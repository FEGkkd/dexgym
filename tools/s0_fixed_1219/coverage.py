"""Fixed-grid coverage of stored frames (no augmentation): out-of-grid points per source (hands / current object /
target), frames with any out-of-grid point, minimum margin to the grid faces (mm, per axis), occupied-cell counts."""
import numpy as np
import torch

from model import GRID, CELL, N_HAND, cell_index, voxelize


@torch.no_grad()
def round_coverage(files, template, chunk=8192):
    tpl = template
    dev = tpl.box.device
    dims = torch.tensor(GRID, device=dev, dtype=torch.float32)
    tot = dict(frames=0, live=0)
    out = {k: [0, 0] for k in ('hand', 'obj', 'tgt')}  # frames with >=1 point out, points out
    margin = torch.full((3,), 1e9, device=dev)
    occ_c, occ_t = [], []
    for f in sorted(files):
        z = np.load(f)
        n = len(z['k'])
        if n == 0:
            continue
        tot['frames'] += n
        tot['live'] += int((~z['warm']).sum()) if 'warm' in z.files else n
        for a in range(0, n, chunk):
            geo = torch.from_numpy(z['geo'][a:a + chunk]).to(dev)
            obj = torch.from_numpy(z['obj'][a:a + chunk]).to(dev)
            goal = torch.from_numpy(z['goal'][a:a + chunk]).to(dev)
            pc = tpl.current(geo, obj)
            tg = tpl.target(goal)
            for key, pts in (('hand', pc[:, :N_HAND, :3]), ('obj', pc[:, N_HAND:, :3]), ('tgt', tg[..., :3])):
                u = cell_index(pts)
                bad = ((u < 0) | (u >= dims)).any(-1)
                out[key][0] += int(bad.any(1).sum())
                out[key][1] += int(bad.sum())
                m = torch.minimum(u.amin((0, 1)), dims - u.amax((0, 1))) * CELL * 1000
                margin = torch.minimum(margin, m)
            vc, _ = voxelize(pc)
            vt, _ = voxelize(tg)
            occ_c.append((vc[..., 0] > 0).flatten(1).sum(1).cpu())
            occ_t.append((vt[..., 0] > 0).flatten(1).sum(1).cpu())
    oc = torch.cat(occ_c).numpy() if occ_c else np.zeros(1)
    ot = torch.cat(occ_t).numpy() if occ_t else np.zeros(1)
    return dict(tot, out_frames={k: v[0] for k, v in out.items()}, out_points={k: v[1] for k, v in out.items()},
                min_margin_mm=[round(float(x), 2) for x in margin.cpu()],
                occ_cur=[int(oc.min()), int(np.median(oc)), int(oc.max())],
                occ_tgt=[int(ot.min()), int(np.median(ot)), int(ot.max())])
