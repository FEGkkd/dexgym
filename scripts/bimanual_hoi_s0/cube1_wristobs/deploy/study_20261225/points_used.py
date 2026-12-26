# points_used.py PACKAGE.npz...: does the policy use the object's points?  Six recorded robot runs of fc_46000 through each network as trained, and with one input held at its mean over the
# records, which takes its information away: the points' 64 numbers, and for comparison the newest measured pose of the block.  Also with the block drawn shorter and longer.
# The records end with empty rows after the run: left out.  new1_p256 (warm start): points 0.01 deg.
import glob, sys
import numpy as np
W = '/DATA/dexgym/wristobs/'; COLUMNS = (380, 975)
elu = lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
def load(path):
    z = np.load(path, allow_pickle=True)
    return {k: np.asarray(z[k], np.float32) for k in z.files if k[:2] in ('w0', 'w1', 'w2', 'w3', 'b0', 'b1', 'b2', 'b3', 'p_') or k.startswith('norm')}
def numbers(p, obs, stretch=1.):
    points = p['p_points'].copy(); points[:, np.argmax(np.ptp(points, 0))] *= stretch; out = []
    for hand, at in enumerate(COLUMNS):
        s = obs[:, at:at+9]; x, y = s[:, 3:6], s[:, 6:9]; q = (s[:, None, :3]+np.einsum('pk,tkj->tpj', points, np.stack((x, y, np.cross(x, y)), 1)))/.05
        v = elu((elu(q@p['p_w0'].T+p['p_b0'])@p['p_w1'].T).max(1)+p['p_b1'])
        out.append(elu(np.concatenate((v, np.tile(np.float32([hand == 0, hand == 1]), (len(obs), 1))), 1)@p['p_w2'].T+p['p_b2']))
    return np.concatenate(out, 1)
def act(p, obs, f):
    a, g = ((obs-p['norm_mean'])/p['norm_std'])@p['w0'].T+p['b0'], f@p['p_enter'].T; x = elu(a+g)
    for k in (1, 2): x = elu(x@p[f'w{k}'].T+p[f'b{k}'])
    return np.tanh(x@p['w3'].T+p['b3']), a, g
difference = lambda A, B: 'fingers mean %.2f deg, 95 %% below %.2f | wrists mean %.2f mm' % (14*np.abs(A-B)[:, :40].mean(), 14*np.percentile(np.abs(A-B)[:, :40], 95), 25*np.abs(A-B)[:, 40:46].reshape(len(A), 2, 3).mean())
O = np.concatenate([np.load(f) for f in sorted(glob.glob(W+'tmp/flip/runs/20261225T13*/obs.npy'))]).astype(np.float32)
O = O[np.isfinite(O).all(1) & (np.abs(O[:, 380:389]).max(1) > .5)][::4]
for path in sys.argv[1:]:
    p = load(path); f = numbers(p, O); A, a, g = act(p, O, f); still = O.copy()
    for at in COLUMNS: still[:, at:at+9] = O[:, at:at+9].mean(0)
    print(path.split('/')[-1], 'on', len(O), 'robot observations; share of the points in the first layer %.3f' % (g.std(0).mean()/a.std(0).mean()))
    print('  points held at their mean        ', difference(A, act(p, O, np.tile(f.mean(0), (len(O), 1)))[0]))
    print('  newest block pose held at its mean', difference(A, act(p, still, f)[0]))
    for s in (.7, 1.3): print('  block drawn %.1f times as long     ' % s, difference(A, act(p, O, numbers(p, O, s))[0]))
