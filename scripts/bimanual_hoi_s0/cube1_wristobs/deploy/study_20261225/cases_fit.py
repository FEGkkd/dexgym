"""cases_fit.py HANDS.npz N BUNDLE OUT.json [FIRST]: the fitted hands as cases of the two-arm exam in MuJoCo (check_sim.py): other physics, the real inference code and the real arm controller."""
import sys, json, numpy as np; D = "/DATA/dexgym/wristobs/code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy/"; h = dict(np.load(sys.argv[1])); n, b, out = int(sys.argv[2]), sys.argv[3], sys.argv[4]; o = int(sys.argv[5]) if len(sys.argv) > 5 else 0
M = json.load(open(D+"measured_hand.json")); kv = json.loads("["+open(D+"finger_kv.txt").read()+"]"); S = dict(r1=[-7, -4, -4, -4, 8, 3.5], r2=[-6.6, -8, -4, -4.6, 8.2, 2.6], r3=[-.5, -1, -4.5, -6.6, 1.2, -9.4], r4=[-1, -1.7, -.2, -3.5, 3.7, -2.9]); K = dict(zero_deg=M["zero_deg"], hands_mm=[[.15, 1.4, 2.15], [-.15, -1.4, -2.15]], finger_band_deg=11.46)
fr = np.maximum(M["friction_deg"], .6); J = []; l = lambda x, d=3: np.asarray(x, float).round(d).tolist()
for i in range(o, o+n):
    H = float(h["hard"][i]); mu = h["mu"][i]; sl, re = np.array(M["spring_slope"]), np.array(M["spring_rest_deg"], float)
    for k in (17, 37): sl[k], re[k] = .06, 15.
    r, x = list(S.items())[i % 4]
    J.append(dict(noise=1, age_ms=[30, 60], vel=30, slow="fit", cal_mm=2, cal_deg=1.2, bundle=b, size=[49.95, 49.95, 99.87], hbias=0, even=1, guard=1, truth=1, hkv=kv, amps=1.5, correct=K, zero=l(np.array(M["zero_deg"])+h["zero"][i], 2), hkp=l(np.repeat(h["strength"][i], 4)), hfric=l(fr*h["kfr"][i], 2),
        skin=[round(.1+.8*H, 3), round(3-2*H, 2)], glove=[round(float(h["closer"][i]), 2)]*2, spring=[l(sl, 4), l(re, 1)], hlag=[.01, .01], mu=float(np.round(mu.mean(), 3)), by_name={f"{s}_finger{k+1}_": [float(np.round(mu[5*j+k], 3)), 0] for j, s in enumerate("lr") for k in range(5)},
        arm_mm=l(h["offset"][i]+np.array(K["hands_mm"]), 2), name=f"{r}_fit_{i}", seed=720+i, start=x))
json.dump(J, open(out, "w")); print(len(J), "cases")
