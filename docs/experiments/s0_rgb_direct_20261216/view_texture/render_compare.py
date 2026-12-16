"""Renders for the view/texture comparison, symmetry check and timing. Runs in the dexgym .venv with
the runtimecheck overlay (torch + warp), from tools/s0_rgb_qz_20261216/dual_latent:
  PYTHONPATH=../runtimecheck:source:entry .venv/bin/python <this> <out.npz>
Uses reference states from data/traj.npz (no physics). Writes renders + timings to <out.npz>/.json."""
import json, os, sys, types, importlib.util
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
import render_dual as rd

z = np.load('data/traj.npz')
cams = json.loads((HERE/'cameras.json').read_text())['T_a13_to_camera']
TH = np.array(cams['H_human_rgb_cc4365b8'])
dev = 'cuda'
K = [0, 120, 240]


def state(k, human=False):
    hp = z['hand_points_human' if human else 'hand_points_ref'][k]
    return types.SimpleNamespace(hand_points=torch.tensor(hp, device=dev).float(),
                                 object_pose=torch.tensor(z['object_pose_ref'][k], device=dev).float())


def batch(ks, human=False, obj=None):
    s = [state(k, human) for k in ks]
    o = torch.stack([x.object_pose for x in s]) if obj is None else obj
    return types.SimpleNamespace(hand_points=torch.stack([x.hand_points for x in s]), object_pose=o)


def img(t):
    return t.permute(0, 2, 3, 1).clamp(0, 255).byte().cpu().numpy()


out = {}
ctr = torch.tensor(z['object_pose_ref'][K, :3], device=dev).float()
out['t0_plain'] = img(rd.render(batch(K), ctr, 'T0', texture=False))
out['t0_tex'] = img(rd.render(batch(K), ctr, 'T0', texture=True))
out['rgb_plain'] = img(rd.render(batch(K), ctr, 'robot_rgb', texture=False))
out['rgb_tex'] = img(rd.render(batch(K), ctr, 'robot_rgb', texture=True))
out['human_tex'] = img(rd.render(batch(K, human=True), ctr, TH, texture=True))
out['human_plain'] = img(rd.render(batch(K, human=True), ctr, TH, texture=False))


# 180 deg about object x, y, z (body frame): plain box is invariant, textured should not be.
def qmul(a, b):  # xyzw
    x1, y1, z1, w1 = a; x2, y2, z2, w2 = b
    return np.array([w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2, w1*w2-x1*x2-y1*y2-z1*z2])


sym = {}
k = 120
c1 = ctr[1:2]
base = z['object_pose_ref'][k]
# no hands: put hand points far away so only the box is seen
far = types.SimpleNamespace(hand_points=torch.full((1, 2, 21, 3), 10., device=dev))
for cam in ['robot_rgb', 'T0']:
    for tex in [False, True]:
        ref = None; row = {}
        for name, q in [('id', [0, 0, 0, 1]), ('x180', [1, 0, 0, 0]), ('y180', [0, 1, 0, 0]), ('z180', [0, 0, 1, 0])]:
            o = base.copy(); o[3:] = qmul(base[3:], q)
            s = types.SimpleNamespace(hand_points=far.hand_points, object_pose=torch.tensor(o, device=dev).float()[None])
            im = rd.render(s, c1, cam, texture=tex)[0].float()
            if ref is None:
                ref = im
                mask = (ref - rd.render(types.SimpleNamespace(hand_points=far.hand_points, object_pose=torch.tensor([[0, 0, 5, 0, 0, 0, 1.]], device=dev)), c1, cam)[0].float()).abs().sum(0) > 0
            row[name] = round(float((im-ref).abs().mean(0)[mask].mean()), 2)
            out[f'sym_{cam}_{int(tex)}_{name}'] = img(im[None])
        sym[f'{cam}_texture={tex}'] = row

# Timing: 96 envs (training size), random reference indices, 300 launches after warm-up.
spec = importlib.util.spec_from_file_location('render_orig', sys.argv[2]); orig = importlib.util.module_from_spec(spec); spec.loader.exec_module(orig)
g = torch.Generator().manual_seed(0)
idx = torch.randint(0, 341, (96,), generator=g).tolist()
bt = batch(idx); cb = torch.tensor(z['object_pose_ref'][idx, :3], device=dev).float()
timing = {}
for name, fn in [('original_file', lambda: orig.render(bt, cb)), ('new_plain_T0', lambda: rd.render(bt, cb, 'T0', texture=False)),
                 ('new_textured_T0', lambda: rd.render(bt, cb, 'T0', texture=True)),
                 ('new_textured_robot_rgb', lambda: rd.render(bt, cb, 'robot_rgb', texture=True))]:
    for _ in range(20): fn()
    torch.cuda.synchronize(); ts = []
    for rep in range(5):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(60): fn()
        b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b)/60)
    timing[name] = dict(ms_per_call_96env_median=round(float(np.median(ts)), 4), ms_runs=[round(t, 4) for t in ts])
same = float((orig.render(bt, cb) - rd.render(bt, cb, 'T0', texture=False)).abs().max())
res = dict(symmetry_mean_abs_diff_on_box_pixels=sym, timing=timing, max_abs_diff_original_vs_new_plain_T0=same,
           gpu=torch.cuda.get_device_name(), frames=K)
print(json.dumps(res, indent=1))
(HERE/'render_check.json').write_text(json.dumps(res, indent=1))
np.savez_compressed(sys.argv[1], **out)
sys.stdout.flush(); os._exit(0)
