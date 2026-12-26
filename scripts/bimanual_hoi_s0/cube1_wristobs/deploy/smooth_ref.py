"""Calmer copy of a policy bundle: the same network, a reference without single-frame wrist jumps that the arms can follow.
usage: smooth_ref.py IN.npz OUT.npz [--wrist FRAMES] [--fingers FRAMES] [--speed RAD_S]
--wrist, --fingers: Gaussian smoothing (sigma, in 20 ms frames); frame 0 and the last frame stay exactly where they are. The block is not touched.
--stretch: the whole reference played that much longer. --speed: where an arm joint would need more than this, the reference (hands, fingers and block together) is played slower.
Why: 2026-12-23 the robot stopped at step 146 because the arm was 5.03 deg behind; the new 1 reference jumps 7 mm in two frames there."""
import argparse, json, sys, numpy as np
import pose_core as C, arm_ik


def gauss(x, sigma):
    if not sigma: return x
    n = int(np.ceil(4*sigma)); k = np.exp(-.5*(np.arange(-n, n+1)/sigma)**2); k /= k.sum()
    y = np.concatenate((2*x[:1]-x[n:0:-1], x, 2*x[-1:]-x[-2:-n-2:-1])).reshape(len(x)+2*n, -1)   # odd reflection keeps both ends
    return np.stack([np.convolve(y[:, i], k, 'valid') for i in range(y.shape[1])], 1).reshape(x.shape)


def steady(q):
    q = q.copy()
    for i in range(1, len(q)): q[i] *= np.where((q[i]*q[i-1]).sum(-1, keepdims=True) < 0, -1, 1)
    return q


def smooth_pose(p, sigma):
    q = gauss(steady(p[..., 3:]), sigma); return np.concatenate((gauss(p[..., :3], sigma), q/np.linalg.norm(q, axis=-1, keepdims=True)), -1)


def at(x, t, pose=False):
    i = np.minimum(t.astype(int), len(x)-2); a = (t-i).reshape(-1, *[1]*(x.ndim-1)); x = np.concatenate((x[..., :3], steady(x[..., 3:])), -1) if pose else x; y = (1-a)*x[i]+a*x[i+1]
    return np.concatenate((y[..., :3], y[..., 3:]/np.linalg.norm(y[..., 3:], axis=-1, keepdims=True)), -1) if pose else y


def joints(b, g, wrist):
    q = [arm_ik.solve(g, wrist[0], b.d['home'])]
    for w in wrist[1:]: q.append(arm_ik.solve(g, w, q[-1], 10))
    return np.array(q)


def main():
    a = argparse.ArgumentParser(); a.add_argument('src'); a.add_argument('dst'); a.add_argument('--wrist', type=float, default=4.); a.add_argument('--fingers', type=float, default=0.); a.add_argument('--speed', type=float); a.add_argument('--stretch', type=float, default=1.); a = a.parse_args()
    b = C.Bundle(a.src); d = dict(b.d); cam = np.eye(4); g = C.Geometry(b, None, cam); n = b.states
    w = smooth_pose(d['wrist_ref'], a.wrist); q = gauss(d['q_ref'], a.fingers); moved = 1e3*np.linalg.norm(w[..., :3]-d['wrist_ref'][..., :3], axis=-1)
    turned = np.degrees(2*np.arccos(np.clip(np.abs((w[..., 3:]*d['wrist_ref'][..., 3:]).sum(-1)), 0, 1))); o, s = d['object_ref'], d['finger_squeeze']
    before, now = [np.abs(np.diff(joints(b, g, x), axis=0)).max(1)*50 for x in (d['wrist_ref'], w)]
    if a.stretch != 1: t = np.linspace(0, n-1, int(round((n-1)*a.stretch))+1); w, o = at(w, t, True), at(o, t, True); q, s = at(q, t), at(s, t)
    if a.speed:
        for _ in range(3):   # slower where needed, with soft transitions
            v = np.abs(np.diff(joints(b, g, w), axis=0)).max(1)*50; f = np.maximum(1, v/a.speed); m = 6
            f = np.array([f[max(0, i-m):i+m+1].max() for i in range(len(f))]); f = gauss(f, 4.); T = np.r_[0, np.cumsum(f)]
            if f.max() < 1.02: break
            t = np.interp(np.linspace(0, T[-1], int(np.ceil(T[-1]))+1), T, np.arange(len(T))); w, o = at(w, t, True), at(o, t, True); q, s = at(q, t), at(s, t)
    now = np.abs(np.diff(joints(b, g, w), axis=0)).max(1)*50
    d.update(wrist_ref=w, q_ref=q, object_ref=o, finger_squeeze=s); info = dict(b.info, total=b.total-n+len(q), reference=dict(source=a.src.split('/')[-1], wrist=a.wrist, fingers=a.fingers, speed=a.speed, stretch=a.stretch))
    np.savez_compressed(a.dst, info=json.dumps(info), **d); c = C.Bundle(a.dst)
    print(a.dst.split('/')[-1], 'controls', b.total, '->', c.total, '(%.1f s)' % (c.total/50), 'wrist moved mm p95/max', np.percentile(moved, 95).round(1), moved.max().round(1), 'deg', np.percentile(turned, 95).round(1), turned.max().round(1),
          '| fastest arm joint rad/s', before.max().round(2), '->', now.max().round(2), 'share over .9', (before > .9).mean().round(3), '->', (now > .9).mean().round(3), 'frame 0 same', bool(np.allclose(w[0], b.d['wrist_ref'][0], atol=1e-9)))


if __name__ == '__main__': main()
