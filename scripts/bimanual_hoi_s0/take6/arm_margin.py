"""arm_margin.py RUNS_DIR...: would the real arms keep up?  The joint commands of recorded two-arm tries (h*/arms.npy, 250 Hz) through the real arm's response as the block task fitted it on
22 robot runs (../cube1_wristobs/deploy/study_20261225/armexam.py: delay 56 ms, w 60, z 1.2, joint acceleration at most 800 deg/s2).  The robot stops when a joint is 5 deg behind."""
import collections, glob, sys

import numpy as np

T, K = .004, 14
for d in sys.argv[1:]:
    A = [np.degrees(np.load(f)[:, :14]) for f in sorted(glob.glob(d + "/h*/arms.npy"))]
    n = np.array([len(a) for a in A]); L = n.max()
    C = np.stack([np.vstack((a, np.repeat(a[-1:], L - len(a), 0))) for a in A])
    x = C[:, 0].copy(); u = np.zeros_like(x); E = np.zeros((len(A), L, 14), np.float32)
    for i in range(L):
        E[:, i] = np.abs(C[:, i] - x)
        u += T * np.clip(3600 * (C[:, max(i - K, 0)] - x) - 144 * u, -800, 800); x = x + T * u
    for k, m in enumerate(n): E[k, m:] = 0
    m = E.max(2); over = m > 4.9; first = [int(o.argmax()) for o in over if o.any()]
    when = collections.Counter(round(i * T) for i in first); joint = collections.Counter("LR"[j // 7] + str(j % 7 + 1) for j in (int(E[k, over[k].argmax()].argmax()) for k in range(len(E)) if over[k].any()))
    print(d.rstrip("/").split("/")[-1], f"| {over.any(1).sum()} of {len(A)} tries pass 4.9 deg | largest per try: median {np.median(m.max(1)):.2f}, 90 % {np.percentile(m.max(1), 90):.2f} | seconds above 4.9: {over.sum(1).mean() * T:.3f} | first at s",
          dict(sorted(when.items())), "joints", dict(sorted(joint.items())), flush=True)
