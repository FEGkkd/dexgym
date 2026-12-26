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
lag = float(os.environ["HLAG"]) if os.environ.get("HLAG") else None   # extra delay of the fingers in s; without it the hands' own (lag_s), else .01.  .035, used for the hands mjs until 2026-12-26 00:50, was 25 ms too long
short = [float(x) for x in os.environ.get("SHORT", "0").split(",")]   # DEG or LEFT,RIGHT: these fingers reach that many degrees less (right middle, ring, little; left index, middle, ring): 6 separates the block policies as the robot does (b6.py)
less = np.zeros((2, 5, 4)); less[1, 2:], less[0, 1:4] = [1, 0, 1, 1], [1, 0, 1, 1]
less *= np.array([short[0], short[-1]])[:, None, None]
slip = [float(x) for x in os.environ["SLIP"].split(",")] if os.environ.get("SLIP") else None   # RATE,S,S,F,F as DEXGYM_FINGER_SLIP: every finger loses its hold RATE times a second; 0 = never.  Without it as fitted to the robot, if the hands have it (srate, slong, sleft: sa1)
thick = float(os.environ.get("GLOVE") or 0.)   # mm added to the fitted glove of every finger: -1, 0 and 1 are the three thicknesses of the exam since 2026-12-26 (medians 0.4, 1.4, 2.4 with the hands sa2; chris cannot measure the soft glove)
J = []
for i in range(int((first or [0])[0]), int((first or [0])[0]) + int(n)):
    H, mu = float(h["hard"][i]), h["mu"][i]
    late = round(float(h["lag_s"][i]), 4) if lag is None and "lag_s" in h else .01 if lag is None else lag
    own = [round(float(x), 3) for x in (h["srate"][i], .5 * h["slong"][i], 1.5 * h["slong"][i], .6 * h["sleft"][i], min(1., 1.4 * h["sleft"][i]))] if slip is None and "srate" in h else slip   # as sim_align/exam_cases.py, group main
    more = {}
    if "soft" in h: more["soft"], more["tors"] = round(float(h["soft"][i]), 4), [round(float(h["tors"][i]), 5), round(float(h["roll"][i]), 5)] if "roll" in h else round(float(h["tors"][i]), 5)
    if "tors" in more and os.environ.get("PADS"): more["tors"] = [round(x * float(os.environ["PADS"]), 5) for x in np.atleast_1d(more["tors"])]   # share of the pads' fitted resistance to turning and rolling
    if more.get("tors") and not any(more["tors"] if isinstance(more["tors"], list) else [more["tors"]]): more["tors"] = 0
    if "turn_fit" in h: more["turn"] = l(h["turn_fit"][i], 2)   # deg about each wrist's axes: how the hands really sit on the arms
    if own and own[0] > 0: more["slips"] = own
    J.append(dict(
        name=f"h{i}", seed=int(os.environ.get("SEED") or 720) + i, mm=5, deg=5, kept=1, open=15, noise=1, age_ms=[30, 60], vel=30, slow="fit", bundle=bundle, size=[49.95, 49.95, 99.87], hbias=0, even=1, guard=1, truth=1,
        hkv=kv, amps=1.5, correct=K, zero=l(np.array(M["zero_deg"]) + h["zero"][i] - less.ravel(), 2), hkp=l(np.repeat(h["strength"][i], 4)), hfric=l(friction * h["kfr"][i], 2),
        skin=[round(.1 + .8 * H, 3), round(3 - 2 * H, 2)], glove=[round(max(.1, float(h["closer"][i]) + thick), 2)] * 2, spring=[l(slope, 4), l(rest, 1)], hlag=[late, late],
        mu=float(np.round(mu.mean(), 3)), by_name={f"{s}_finger{k + 1}_": [float(np.round(mu[5 * j + k], 3)), 0] for j, s in enumerate("lr") for k in range(5)},
        arm_mm=l(h["offset"][i] + np.array(K["hands_mm"]), 2), **more))
Path(out).write_text(json.dumps(J))
print(len(J), "cases")
