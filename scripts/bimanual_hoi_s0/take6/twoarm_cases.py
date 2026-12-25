"""twoarm_cases.py HANDS.npz N BUNDLE OUT.json [FIRST]: cases for `twoarm.sh run`, as the block task's own two-arm exam makes them (../cube1_wristobs/deploy/study_20261225/eki_mj.py, cases):
N hands from number FIRST (0) on, of those fitted for this simulation to the robot's recordings, camera noise and delays, arm lag, the robot's corrections and command limits, the block's real size."""
import json, os, sys
from pathlib import Path

import numpy as np

hands, n, bundle, out, *first = sys.argv[1:]
D = Path(__file__).resolve().parents[1] / "cube1_wristobs/deploy"
h, M = dict(np.load(hands)), json.loads((D / "measured_hand.json").read_text())
kv = json.loads("[" + (D / "finger_kv.txt").read_text() + "]")
K = dict(zero_deg=M["zero_deg"], hands_mm=[[.15, 1.4, 2.15], [-.15, -1.4, -2.15]], finger_band_deg=11.46)
friction, l = np.maximum(M["friction_deg"], .6), lambda x, d=3: np.asarray(x, float).round(d).tolist()
slope, rest = np.array(M["spring_slope"]), np.array(M["spring_rest_deg"], float)
slope[[17, 37]], rest[[17, 37]] = .06, 15.
lag = float(os.environ.get("HLAG", .01))   # extra delay of the fingers in s: .01 for the hands mjw and mjv, .035 (measured on the robot) for mjs
short = [float(x) for x in os.environ.get("SHORT", "0").split(",")]   # DEG or LEFT,RIGHT: these fingers reach that many degrees less (right middle, ring, little; left index, middle, ring): 6 separates the block policies as the robot does (b6.py)
less = np.zeros((2, 5, 4)); less[1, 2:], less[0, 1:4] = [1, 0, 1, 1], [1, 0, 1, 1]
less *= np.array([short[0], short[-1]])[:, None, None]
slip = [float(x) for x in os.environ["SLIP"].split(",")] if os.environ.get("SLIP") else None   # RATE,S,S,F,F as DEXGYM_FINGER_SLIP: every finger loses its hold RATE times a second
J = []
for i in range(int((first or [0])[0]), int((first or [0])[0]) + int(n)):
    H, mu = float(h["hard"][i]), h["mu"][i]
    J.append(dict(
        name=f"h{i}", seed=720 + i, mm=5, deg=5, kept=1, open=15, noise=1, age_ms=[30, 60], vel=30, slow="fit", bundle=bundle, size=[49.95, 49.95, 99.87], hbias=0, even=1, guard=1, truth=1,
        hkv=kv, amps=1.5, correct=K, zero=l(np.array(M["zero_deg"]) + h["zero"][i] - less.ravel(), 2), hkp=l(np.repeat(h["strength"][i], 4)), hfric=l(friction * h["kfr"][i], 2),
        skin=[round(.1 + .8 * H, 3), round(3 - 2 * H, 2)], glove=[round(float(h["closer"][i]), 2)] * 2, spring=[l(slope, 4), l(rest, 1)], hlag=[lag, lag],
        mu=float(np.round(mu.mean(), 3)), by_name={f"{s}_finger{k + 1}_": [float(np.round(mu[5 * j + k], 3)), 0] for j, s in enumerate("lr") for k in range(5)},
        arm_mm=l(h["offset"][i] + np.array(K["hands_mm"]), 2), **({"soft": round(float(h["soft"][i]), 4), "tors": round(float(h["tors"][i]), 5)} if "soft" in h else {}), **({"slips": slip} if slip else {})))
Path(out).write_text(json.dumps(J))
print(len(J), "cases")
