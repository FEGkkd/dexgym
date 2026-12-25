"""eki_mjn.py (2026-12-25 15:50: finger delay .035 s as measured on the robot, instead of .01; robot runs of fc_46000 and k4_15000 added; h1 held out). eki_mj.py init NAME N FROM | cases NAME OUT.json | feats NAME TAG | step PREV NEXT ALPHA: the same fit as eki.py for the two-arm simulation (MuJoCo, check_sim.py): real inference code, real arm controller, other contact model.
Unknowns: the 79 of eki.py and two of this engine: time constant of the contact (soft) and resistance against turning on a finger tip (tors)."""
import os, sys, json, numpy as np; os.environ.setdefault("NW", "46"); os.environ.setdefault("X41", "1"); import eki as E
CAL = [float(v) for v in os.environ.get("CAL", "0,0").split(",")]   # constant camera error per arm, mm and deg ABOUT THE CAMERA. Until 2026-12-25 05:10 this was 2,1.2: 9 mm at the block per arm, 12 mm left against right, on top of "offset"; the robot has 4-5 mm left against right, already corrected
D = "/DATA/dexgym/wristobs/code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy/"; CODE = "/DATA/dexgym/wristobs/code/"; W = E.W; B = dict(fc46="fc_46000", v42="v_42000", k822="k8_22000", k620="k6_20000", s39="s_39000")   # h1 (9 of 9) stays out, to check with
STOPPED = {"20261225T142621", "20261225T142749"}; E.F.SKIP |= {"20261225T183642"}   # the arm guard ended these two runs: nothing is known after that
def robot():
    z = E.F.z; out = {}
    for k, p in B.items():
        i = [j for j in range(len(z["runs"])) if str(z["policy"][j]) == p and str(z["runs"][j]) not in E.F.SKIP]; m = E.feats(z["rec"][i]); m = np.stack([q if str(z["runs"][j]) in STOPPED else E.fill(q[None])[0] for j, q in zip(i, m)]); n = np.maximum(np.isfinite(m).sum(0), 1)
        out[k] = (np.nanmedian(m, 0), np.sqrt(np.nanvar(m, 0)/np.maximum(n-1, 1)+(E.FLOOR*2.)**2), len(i))
    return out
def phys(x): p = E.phys(x[:, :E.NX]); p.update(srate=(1.2*np.exp(.7*x[:, E.NX+2])).clip(0, 5), sleft=(.3*np.exp(.5*x[:, E.NX+3])).clip(.05, .9), slong=(.25*np.exp(.4*x[:, E.NX+4])).clip(.08, .7), soft=(.014*np.exp(.5*x[:, E.NX])).clip(.005, .04), tors=(.002*np.exp(.9*x[:, E.NX+1])).clip(1e-4, .012)); return p
def save(n, x): np.savez(W+n+"_hands.npz", **phys(x)); np.save(W+n+"_x.npy", x)
def cases(h, pol, idx):
    M = json.load(open(D+"measured_hand.json")); kv = json.loads("["+open(D+"finger_kv.txt").read()+"]"); S = list(dict(r1=[-7, -4, -4, -4, 8, 3.5], r2=[-6.6, -8, -4, -4.6, 8.2, 2.6], r3=[-.5, -1, -4.5, -6.6, 1.2, -9.4], r4=[-1, -1.7, -.2, -3.5, 3.7, -2.9]).values())
    K = dict(zero_deg=M["zero_deg"], hands_mm=[[.15, 1.4, 2.15], [-.15, -1.4, -2.15]], finger_band_deg=11.46); fr = np.maximum(M["friction_deg"], .6); l = lambda x, d=3: np.asarray(x, float).round(d).tolist(); J = []
    for p in pol:
        for i in idx:
            H = float(h["hard"][i]); mu = h["mu"][i]; sl, re = np.array(M["spring_slope"]), np.array(M["spring_rest_deg"], float); sl[[17, 37]], re[[17, 37]] = .06, 15.
            J.append(dict(noise=1, age_ms=[30, 60], vel=30, slow="fit", cal_mm=CAL[0], cal_deg=CAL[1], bundle=f"artifacts/cube_new1/deploy/new1_{B.get(p, p)}_low.npz", size=[49.95, 49.95, 99.87], hbias=0, even=1, guard=1, truth=1, hkv=kv, amps=1.5, correct=K, zero=l(np.array(M["zero_deg"])+h["zero"][i], 2), hkp=l(np.repeat(h["strength"][i], 4)),
                hfric=l(fr*h["kfr"][i], 2), skin=[round(.1+.8*H, 3), round(3-2*H, 2)], glove=[round(float(h["closer"][i]), 2)]*2, spring=[l(sl, 4), l(re, 1)], hlag=[.035, .035], mu=float(np.round(mu.mean(), 3)), by_name={f"{s}_finger{k+1}_": [float(np.round(mu[5*j+k], 3)), 0] for j, s in enumerate("lr") for k in range(5)},
                arm_mm=l(h["offset"][i]+np.array(K["hands_mm"]), 2), name=f"{p}__{i}", seed=720+int(i), start=S[i % 4], **({"soft": round(float(h["soft"][i]), 4), "tors": round(float(h["tors"][i]), 5), "slips": [round(float(h["srate"][i]), 2), round(.5*float(h["slong"][i]), 3), round(1.5*float(h["slong"][i]), 3), round(.6*float(h["sleft"][i]), 3), round(min(1., 1.4*float(h["sleft"][i])), 3)]} if "soft" in h else {})))
    return J
def feats(tag, n):   # same columns as robot_feat.py
    sys.path.insert(0, D); import pose_core as C; from scipy.spatial.transform import Rotation as R; b = C.Bundle(__import__("pathlib").Path(CODE+"artifacts/cube_new1/deploy/new1_v_42000_low.npz")); ref = np.asarray(b.d["object_ref"]); IR = np.linalg.inv(np.stack([C.mat(p) for p in ref])); Wm = np.asarray(b.d["world_from_reference"])[:3, :3]
    WK = [k for k in b.d if 'wrist' in k and np.asarray(b.d[k]).ndim == 3 and len(b.d[k]) == len(ref)]; wref = np.asarray(b.d[WK[0]]); sym = [np.asarray(s)[:3, :3] for s in C.box_rotations()]; KS = np.arange(0, 714, 5); out = {}; ends = {}
    for q in B:
        rec = np.full((n, len(KS), 53), np.nan, np.float32); rec[..., 12] = 0; end = np.zeros(n)
        for i in range(n):
            d = f"{CODE}artifacts/cube_new1/sim2sim/{tag}/{q}__{i}/"
            try: T, P, H = np.load(d+"truth.npy"), np.load(d+"path.npy"), np.load(d+"hands.npz")["hands"]
            except Exception: continue
            if len(T) < 15: continue
            end[i] = len(T); Q = R.from_quat(T[:, 57:61]).as_matrix(); s = min(sym, key=lambda s: C.angle(IR[0][:3, :3]@Q[8]@s))
            for a, k in enumerate(KS):
                if k+1 >= len(T): break
                c = max(0, k+1-10); rec[i, a, :3] = R.from_matrix(IR[c][:3, :3]@Q[k]@s).as_rotvec(degrees=True); rec[i, a, 3:6] = Wm@(1000*(T[k, 54:57]-ref[c, :3])); rec[i, a, 6:12] = ((1000*(P[k+1, 15:29].reshape(2, 7)[:, :3]-wref[c, :, :3]))@Wm.T).ravel(); rec[i, a, 12] = 1; rec[i, a, 13:] = np.degrees(H[k, :40]-H[max(k-1, 0), 40:])
        out[q] = rec; ends[q] = end
    return out, ends
if __name__ == "__main__":
    np.seterr(all="ignore"); c = sys.argv[1]
    if c == "init":   # around the hands fitted on the GPU, but wide
        r = np.random.default_rng(5); x = np.load(W+sys.argv[4]+"_x.npy"); n = int(sys.argv[3]); y = np.concatenate([x.mean(0)+.8*r.normal(size=(n, E.NX)), r.normal(size=(n, 2))], 1); save(sys.argv[2], y)
    if c == "again": r = np.random.default_rng(6); x = np.load(W+sys.argv[4]+"_x.npy"); n = int(sys.argv[3]); y = np.concatenate([x.mean(0)+float(sys.argv[5])*r.normal(size=(n, x.shape[1])), r.normal(size=(n, 3))], 1); save(sys.argv[2], y)   # new spread around an earlier fit
    if c == "cases": h = dict(np.load(W+sys.argv[2]+"_hands.npz")); J = cases(h, list(B), range(len(h["hard"]))); json.dump(J, open(sys.argv[3], "w")); print(len(J), "cases")
    if c == "feats": n = len(np.load(W+sys.argv[2]+"_x.npy")); o, e = feats(sys.argv[3], n); np.savez(W+sys.argv[2]+"_mj.npz", **o, **{"end_"+k: v for k, v in e.items()}); print("finished", {k: "%d/%d" % ((v >= 710).sum(), (v > 0).sum()) for k, v in e.items()}, "| lost before 4.6 s, 4.6-5.8, 5.8-8.6, 8.6-10.6, later", {k: np.histogram(v[(v > 0) & (v < 710)]/50, [0, 4.6, 5.8, 8.6, 10.6, 99])[0].tolist() for k, v in e.items()})
    if c == "step":
        prev, nxt, al = sys.argv[2], sys.argv[3], float(sys.argv[4]); np.random.seed(7); Rb = robot(); x = np.load(W+prev+"_x.npy"); z = np.load(W+prev+"_mj.npz"); S = {k: E.fill(E.feats(z[k])) for k in Rb}
        Y = np.concatenate([np.clip(S[k], -E.MAX, E.MAX).reshape(len(x), -1) for k in Rb], 1); y = np.concatenate([np.clip(Rb[k][0], -E.MAX, E.MAX).ravel() for k in Rb]); s = np.concatenate([Rb[k][1].ravel() for k in Rb]); ok = np.isfinite(y); Y, y = Y[:, ok]/s[ok], y[ok]/s[ok]; m = np.sqrt(((Y-y)**2).mean(1)); k0 = np.sqrt(((Y.mean(0)-y)**2).mean())
        print("misfit per observation, median hand %.3f, best 5 %% %.3f" % tuple(np.percentile(m, [50, 5])), "| of the ensemble mean %.3f" % k0, "| per policy", {k: round(float(np.median(np.sqrt((((np.clip(S[k], -E.MAX, E.MAX)-np.clip(Rb[k][0], -E.MAX, E.MAX))/Rb[k][1])**2).mean((1, 2))))), 2) for k in Rb})
        if nxt != "-":
            A, Dm = x-x.mean(0), Y-Y.mean(0); N = len(x); e = y+np.random.normal(size=Y.shape)*np.sqrt(al)-Y; G = np.linalg.solve(Dm@Dm.T/(N-1)+al*np.eye(N), Dm@e.T); x2 = x+(A.T@G/(N-1)).T; x2 = x2.mean(0)+(x2-x2.mean(0))*1.05; save(nxt, x2); v = phys(x2)
            for k in ("hard", "closer", "strength", "mu", "kfr", "soft", "tors", "srate", "sleft", "slong"): print("%-9s" % k, np.percentile(v[k], [10, 50, 90]).round(4).tolist(), "" if v[k].ndim == 1 else "fingers "+str(np.median(v[k], 0).round(2).tolist()))
            print("offset mm L", np.median(v["offset"], 0)[0].round(1), "R", np.median(v["offset"], 0)[1].round(1), "| spread of the unknowns", x2.std(0).mean().round(2))
