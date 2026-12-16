"""Object-centred human crops for A13 (cc4365b8 main RGB), deterministic window + fixed augmentation bank.

Run with an interpreter that has cv2 (e.g. hoi_mocap anyhand env):
  PYTHONPATH=<s0_hold_selection dir> python prep_human.py <out.npz>
Window: 0.20 m square at the depth of the offline object centre (camera frame, FoundationPose
track of the human clip) projected with the camera intrinsics. Index 0 of every frame is the
clean crop; 1..A-1 add a small shift/scale jitter and brightness/colour gain (training only).
"""
import sys, glob, json, numpy as np, cv2
import screen as sc

A, SPAN, SIZE = 8, 0.20, 160   # relation_dino_v1 used 224; same RNG draws, so the same jitter per crop
c, a, h, ab, j = sc.source(13)
K = h['camera_intrinsics']
P = h['object_pose'][:341, :3, 3]
src = h['nearest_source_frame_id'][:341]
ref = np.load(sys.argv[2] if len(sys.argv) > 2 else 'data/human.npz')['src']
assert np.array_equal(ref, src), 'frame alignment differs from release human.npz'
root = glob.glob('/home/ubuntu/hoi_ws/recordings/*cc4365b8')[0] + '/rgb'
rng = np.random.default_rng(20261216)
out = np.empty((341, A, SIZE, SIZE, 3), np.uint8)
meta = np.zeros((341, A, 6), np.float32)  # du, dv (fraction of window), scale, brightness, gain_r, gain_b
PAD = 800
for k in range(341):
    im = cv2.imread(f'{root}/{src[k]:06}.jpg')
    pad = cv2.copyMakeBorder(im, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
    u, v, _ = (K @ P[k]) / P[k, 2]
    size = K[0, 0] * SPAN / P[k, 2]
    for i in range(A):
        if i == 0:
            du = dv = 0.; s = 1.; br = 1.; gain = np.ones(3)
        else:
            du, dv = rng.uniform(-.06, .06, 2); s = rng.uniform(.95, 1.05)
            br = rng.uniform(.85, 1.15); gain = rng.uniform(.93, 1.07, 3)
        half = .5 * size * s
        cu, cv_ = u + du * size + PAD, v + dv * size + PAD
        x0, y0, w = int(round(cu - half)), int(round(cv_ - half)), int(round(2 * half))
        crop = cv2.resize(pad[y0:y0 + w, x0:x0 + w], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        crop = crop[:, :, ::-1].astype(np.float32)
        out[k, i] = np.clip(crop * br * gain, 0, 255).astype(np.uint8)
        meta[k, i] = (du, dv, s, br, gain[0], gain[2])
np.savez_compressed(sys.argv[1], crops=out, meta=meta, src=src, center_camera=P, intrinsics=K)
print('saved', out.shape, 'window px', K[0, 0] * SPAN / P[:, 2].max(), K[0, 0] * SPAN / P[:, 2].min())
