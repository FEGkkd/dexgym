"""Cross-machine consistency (local workstation vs cloud GPU), minimal set.

usage (tool dir): ./run.sh checks/remote_verify.py ref OUT.npz      # local: write inputs + reference outputs
                  ./run.sh checks/remote_verify.py cmp REF.npz       # remote: recompute and report max differences
                  ./run.sh checks/remote_verify.py teacher            # Teacher nominal on the CPU harness
                  ./run.sh checks/remote_verify.py bench ARCH STEPS   # train-step time / peak memory at 416 x 24
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import simcore as sc  # noqa: E402
import model as Mo  # noqa: E402
from model import Student, CloudTemplate, build_template  # noqa: E402

R0 = Path('/home/ubuntu/dexgym/tools/s0_e2e_gt16_s1_1218/data/r00')
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def make(arch, tpl, dev, teacher):
    torch.manual_seed(1000)
    st = Student(tpl, arch=arch)
    st.from_teacher(teacher)
    return st.to(dev).channels_last().eval()


def shifted(p, d):
    p = p.clone()
    p[..., :3] += torch.as_tensor(d, dtype=p.dtype, device=p.device)
    return p


def outputs(inp, dev):
    env = sc.make_env()
    tpl_args = build_template(env)
    tpl = CloudTemplate(**tpl_args)
    teacher = sc.teacher()
    T = lambda k: torch.as_tensor(inp[k], device=dev)
    x, geo, obj, goal = T('x'), T('geo'), T('obj'), T('goal')
    out = {f'tpl_{k}': np.asarray(v, dtype=np.float64) for k, v in tpl_args.items()}
    iso = {}
    with torch.no_grad():
        for arch in ('D', 'A'):
            st = make(arch, tpl.to(dev) if hasattr(tpl, 'to') else tpl, dev, teacher)
            vc, vt, _, _ = st.grids(geo, obj, goal)
            for n, v in (('vc', vc), ('vt', vt)):
                v = v.double().flatten(1, 3)  # (M, cells, 7)
                out[f'{arch}_{n}_sum'] = v.sum(1).cpu().numpy()
                out[f'{arch}_{n}_sq'] = (v ** 2).sum(1).cpu().numpy()
                out[f'{arch}_{n}_nnz'] = (v[..., 0] != 0).sum(1).cpu().numpy()
                w = torch.arange(1, v.shape[1] + 1, device=dev, dtype=torch.float64)[None, :, None]
                out[f'{arch}_{n}_wsum'] = (v * w).sum(1).cpu().numpy()  # position-sensitive
            f, xn, pre = st.visual(x, geo, obj, goal)
            out[f'{arch}_feat'] = f.float().cpu().numpy()
            a, _ = st(x[None, :32], geo[None, :32], obj[None, :32], goal[None, :32])
            out[f'{arch}_act'] = a.float().cpu().numpy()
            # two-way isolation (W01c): goal move leaves current channels unchanged and vice versa
            w_cur, w_tgt = 0., 0.
            for d in ([.005, 0, 0], [0, -.005, 0], [0, 0, .005], [.02, .01, -.01]):
                vc1, vt1, _, _ = st.grids(geo, obj, shifted(goal, d))
                vc2, vt2, _, _ = st.grids(geo, shifted(obj, d), goal)
                w_cur = max(w_cur, float((vc1 - vc).abs().max()))
                w_tgt = max(w_tgt, float((vt2 - vt).abs().max()))
            iso[arch] = dict(cur_when_goal_moves=w_cur, tgt_when_obj_moves=w_tgt)
    return out, iso


def main():
    mode = sys.argv[1]
    dev = 'cuda'
    if mode == 'ref':
        z = np.load(R0 / 'shard.w00.npz')
        i = np.sort(np.random.default_rng(0).choice(len(z['k']), 64, replace=False))
        inp = dict(x=z['obs'][i][:, Mo.KEEP].astype(np.float32), geo=z['geo'][i], obj=z['obj'][i], goal=z['goal'][i])
        out, iso = outputs(inp, dev)
        np.savez_compressed(sys.argv[2], **{f'in_{k}': v for k, v in inp.items()}, **out)
        log('ref written', sys.argv[2], json.dumps(iso))
    elif mode == 'cmp':
        z = np.load(sys.argv[2])
        inp = {k[3:]: z[k] for k in z.files if k.startswith('in_')}
        out, iso = outputs(inp, dev)
        res = {}
        for k, v in out.items():
            r = z[k]
            scale = max(float(np.abs(r).max()), 1e-12)
            res[k] = dict(max_abs=float(np.abs(v - r).max()), rel=float(np.abs(v - r).max() / scale))
        res['isolation'] = iso
        res['device'] = torch.cuda.get_device_name()
        print(json.dumps(res, indent=1))
        (HERE / 'checks/remote_verify_cmp.json').write_text(json.dumps(res, indent=1))
    elif mode == 'teacher':
        import jobs as J
        from pool import Pool
        job = J.dev_jobs()[0]
        pool = Pool(1, 1)
        res, frames, sec = pool.run([job])
        pool.close()
        r = res[0]
        log('teacher nominal', dict(steps=r['steps'], ok=r['ok'], complete=r['complete'], reason=r['reason'],
                                    pos_rms=round(r['pos_rms'], 3), rot_rms=round(r['rot_rms'], 3)))
    elif mode == 'bench':
        from train import Data, make_opt, train
        arch, steps = sys.argv[2], int(sys.argv[3])
        env = sc.make_env()
        tpl = CloudTemplate(**build_template(env))
        st = make(arch, tpl, dev, sc.teacher())
        data = Data(device='cuda', store='cpu')
        data.add_files(sorted(R0.glob('shard.w0[0-3].npz')), 0)
        opt = make_opt(st, 3e-4, .2)
        torch.cuda.reset_peak_memory_stats()
        h = train(st, opt, data, steps, B=416, L=24, burn=8, seed=0, log=log, every=max(1, steps // 4))
        torch.cuda.synchronize()
        log('bench', arch, dict(steps=steps, sec_per_step=round(h[-1]['sec'] / steps, 3),
                                peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)))


if __name__ == '__main__':
    main()
