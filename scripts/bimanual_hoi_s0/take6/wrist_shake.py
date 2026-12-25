"""wrist_shake.py BUNDLE.npz RUN_DIR...: how much the commanded wrists shake in recorded two-arm tries, and whether the reference or the policy does it.
Angular acceleration in deg/s2 (95th percentile within a try, median over the tries): reference, command, and what the policy adds to the reference alone.
The real arm joints accelerate by at most about 800."""
import glob, sys

import numpy as np
from scipy.spatial.transform import Rotation as R

w = np.load(sys.argv[1])["wrist_ref"]
acc = lambda r: np.percentile(np.linalg.norm(np.degrees(np.diff((r[:-1].inv() * r[1:]).as_rotvec(), axis=0) / .02 ** 2), axis=1), 95)
for d in sys.argv[2:]:
    out = []
    for f in sorted(glob.glob(d + "/h*/path.npy")):
        p, t = np.load(f), np.load(f.replace("path", "truth")); n = min(len(p), len(t))
        if n < 200: continue
        k = np.clip(t[:n, 61].astype(int) - 1, 0, len(w) - 1); r = []
        for h in (0, 1):
            b, c = R.from_quat(w[k, h, 3:]), R.from_quat(p[:n, 4 + 7 * h:8 + 7 * h]); r += [acc(b), acc(c), acc(b.inv() * c)]
        out.append(r)
    m = np.median(out, 0).round().astype(int).tolist()
    print(d.rstrip("/").split("/")[-1], f"| {len(out)} tries | left: reference {m[0]}, command {m[1]}, policy alone {m[2]} | right: reference {m[3]}, command {m[4]}, policy alone {m[5]}", flush=True)
