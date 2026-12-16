"""True pitch of the human main camera (cc4365b8) from the table plane in its own depth frames.
A13 is the human colour camera frame with fixed axis permutation (z_A13 = -y_cam), so A13 assumes
this camera looked horizontally. Fit the dominant plane in the lower image half (white table).
Run with any python that has numpy + cv2."""
import glob, json, sys
from pathlib import Path
import numpy as np, cv2

T = Path(glob.glob(str(Path.home()/'hoi_ws/recordings/*cc4365b8'))[0])
cfg = json.loads((T/'calibration.json').read_text())
K = np.reshape(cfg['depth']['K'], (3, 3)); Rd2c = np.array(cfg['depth_to_rgb']['rotation_matrix'])
rng = np.random.default_rng(0)
out = []
for f in [int(a) for a in sys.argv[1:]] or [154, 274, 394]:
    d = cv2.imread(str(T/f'depth/{f:06d}.png'), cv2.IMREAD_UNCHANGED).astype(float) * 1e-3
    v, u = np.mgrid[:d.shape[0], :d.shape[1]]
    m = (d > .2) & (d < 2.5) & (v > d.shape[0]*float(__import__("os").environ.get("VFRAC", ".55")))
    z = d[m]; P = np.stack([(u[m]-K[0, 2])*z/K[0, 0], (v[m]-K[1, 2])*z/K[1, 1], z], 1)
    best = (0, None)
    for _ in range(1500):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1]-s[0], s[2]-s[0]); nn = np.linalg.norm(n)
        if nn < 1e-9: continue
        n /= nn; inl = np.abs((P-s[0]) @ n) < .006
        if inl.sum() > best[0]: best = (inl.sum(), inl)
    Q = P[best[1]]; c = Q.mean(0); n = np.linalg.svd(Q-c)[2][-1]
    if n @ c > 0: n = -n                      # normal points toward the camera (up, off the table)
    n_rgb = Rd2c @ n
    pitch = np.degrees(np.arcsin(np.clip(-n_rgb @ np.array([0, 0, 1.]), -1, 1)))  # optical axis below horizon
    roll = np.degrees(np.arctan2(n_rgb[0], -n_rgb[1]))
    height = float(-(c @ n))
    out.append(dict(frame=f, inlier_frac=round(float(best[0]/len(P)), 3), up_in_rgb_cam=n_rgb.round(4).tolist(),
                    pitch_down_deg=round(float(pitch), 2), roll_deg=round(float(roll), 2), height_above_table_mm=round(height*1000, 1)))
print(json.dumps(out, indent=1))
json.dump(out, open(Path(__file__).with_suffix('.json'), 'w'), indent=1)
