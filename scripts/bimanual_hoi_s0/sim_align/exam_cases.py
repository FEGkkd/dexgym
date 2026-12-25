"""exam_cases.py HANDS.npz OUT.json POLICY... [GROUP=main] [N=99] [SET='{"tors": [0.004, 0.004]}']: cases of the two-arm exam for a hands file, as study_20261225/set5.py makes them.
Besides the columns of msx_hands.npz a file may hold lag_s (delay on top of the drive's own, s; without it .035 as before) turn_fit (deg, left and right, about the wrists' axes) roll (resistance to rolling, m) and stick (N a finger resists sliding with beyond friction x normal force)."""
import json, sys
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; D = HERE.parent/"cube1_wristobs/deploy"; ART = HERE.parents[2]/"artifacts/sim_align"


def cases(h, pol, idx, group="main"):
    M = json.loads((D/"measured_hand.json").read_text()); kv = json.loads("["+(D/"finger_kv.txt").read_text()+"]"); S = [[-7, -4, -4, -4, 8, 3.5], [-6.6, -8, -4, -4.6, 8.2, 2.6], [-.5, -1, -4.5, -6.6, 1.2, -9.4], [-1, -1.7, -.2, -3.5, 3.7, -2.9]]
    K = dict(zero_deg=M["zero_deg"], hands_mm=[[.15, 1.4, 2.15], [-.15, -1.4, -2.15]], finger_band_deg=11.46); fr = np.maximum(M["friction_deg"], .6); l = lambda x, d=3: np.asarray(x, float).round(d).tolist(); J = []
    for p in pol:
        for i in idx:
            H = float(h["hard"][i]); mu = np.array(h["mu"][i])*(.7 if group == "slick" else 1.); sl, re = np.array(M["spring_slope"]), np.array(M["spring_rest_deg"], float); sl[[17, 37]], re[[17, 37]] = .06, 15.; lag = round(float(h["lag_s"][i]), 4) if "lag_s" in h else .035; zero = np.array(M["zero_deg"])+h["zero"][i]
            if group == "short":
                for s, f in ((1, 2), (1, 3), (1, 4), (0, 1), (0, 2), (0, 3)): zero[20*s+4*f:20*s+4*f+4] += -6*np.array([1, 0, 1, 1])
            j = dict(noise=1, age_ms=[30, 60], vel=30, slow="fit", cal_mm=0., cal_deg=0., bundle=str(ART/f"bundles/new1_{p}_low.npz"), size=[49.95, 49.95, 99.87], hbias=0, even=1, guard=1, truth=1, hkv=kv, amps=1.5, correct=K, zero=l(zero, 2), hkp=l(np.repeat(h["strength"][i], 4)),
                     hfric=l(fr*h["kfr"][i], 2), skin=[round(.1+.8*H, 3), round(3-2*H, 2)], glove=[round(float(h["closer"][i]), 2)]*2, spring=[l(sl, 4), l(re, 1)], hlag=[lag, lag], mu=float(np.round(mu.mean(), 3)), by_name={f"{s}_finger{k+1}_": [float(np.round(mu[5*a+k], 3)), 0] for a, s in enumerate("lr") for k in range(5)},
                     arm_mm=l(h["offset"][i]+np.array(K["hands_mm"]), 2), name=f"{group}_{p}__{i}", seed=6720+int(i), start=S[i % 4])
            if "soft" in h: j |= dict(soft=round(float(h["soft"][i]), 4), tors=[round(float(h["tors"][i]), 5), round(float(h["roll"][i]), 5)] if "roll" in h else round(float(h["tors"][i]), 5))
            if "stick" in h: j["stick"] = round(float(h["stick"][i]), 3)
            if "turn_fit" in h: j["turn"] = l(h["turn_fit"][i], 2)
            if group == "slip": j["slips"] = [2, .1, .4, .1, .4]
            elif group == "main" and "srate" in h: j["slips"] = [round(float(h["srate"][i]), 2), round(.5*float(h["slong"][i]), 3), round(1.5*float(h["slong"][i]), 3), round(.6*float(h["sleft"][i]), 3), round(min(1., 1.4*float(h["sleft"][i])), 3)]
            J.append(j)
    return J


if __name__ == "__main__":
    h = dict(np.load(sys.argv[1])); a = [x for x in sys.argv[3:] if "=" not in x]; o = dict(x.split("=", 1) for x in sys.argv[3:] if "=" in x); n = min(len(h["hard"]), int(o.get("N", 999)))
    J = [j for g in o.get("GROUP", "main").split(",") for j in cases(h, a, range(n), g)]; [j.update(json.loads(o.get("SET") or "{}")) for j in J]; json.dump(J, open(sys.argv[2], "w")); print(len(J), "cases")
