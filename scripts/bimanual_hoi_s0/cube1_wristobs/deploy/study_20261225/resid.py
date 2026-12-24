"""resid.py GPU_TAG MJ_TAG: what both fitted simulations still get wrong: robot median and simulated median (hands that behaved like the robot run at that time) per policy, 1 s blocks."""
import os, sys, numpy as np; os.environ["NW"] = "46"; os.environ["X41"] = "1"; import eki as E; np.seterr(all="ignore"); z = E.F.z
PS = dict(v42=["v_42000"], s39=["s_39000"], h1=["h1_39000"], x41=["x_41000"]); g = np.load(E.W+sys.argv[1]+".npz", allow_pickle=True); m = int(g["m"]); G = {str(n): g["rec"][i*m:(i+1)*m] for i, n in enumerate(g["names"])}; M = np.load(E.W+sys.argv[2]+"_mj.npz")
C = dict(turn=slice(0, 3), pos=slice(3, 6), wristL=slice(6, 9), wristR=slice(9, 12)); T = [(a, a+10) for a in range(5, 141, 10)]; lab = ["x", "y", "z"]
def med(r, a, b, s): v = np.asarray(r, float)[:, a:b, s]; on = np.asarray(r)[:, a:b, 12:13] > .5; v = np.where(on, v, np.nan); return np.nanmedian(np.nanmean(v, 1), 0)
print("columns: seconds", [f"{a/10:.1f}" for a, _ in T])
for k, ps in PS.items():
    R = z["rec"][[j for j in range(len(z["runs"])) if z["policy"][j] in ps and z["runs"][j] not in E.F.SKIP]]
    for n, s in C.items():
        for d in range(3):
            q = slice(s.start+d, s.start+d+1); r = np.array([med(R, a, b, q)[0] for a, b in T]); u = np.array([med(G[k], a, b, q)[0] for a, b in T]); v = np.array([med(M[k], a, b, q)[0] for a, b in T]); th = 8 if n == "turn" else 3
            if ((np.abs(u-r) > th) & (np.abs(v-r) > th) & (np.sign(u-r) == np.sign(v-r))).sum() >= 2: f = lambda a: " ".join("%4.0f" % x for x in a); print("%-4s %-7s%s robot %s\n%16s GPU   %s\n%16s two   %s" % (k, n, lab[d], f(r), "", f(u), "", f(v)))
L = lambda r, s: np.abs(np.where(np.asarray(r)[:, :, 12:13] > .5, np.asarray(r)[:, :, s], np.nan))
print("\nfinger command minus reading, deg, mean over 0.5-14 s: joints where both simulations differ from the robot by more than 1 deg the same way")
for k, ps in PS.items():
    R = z["rec"][[j for j in range(len(z["runs"])) if z["policy"][j] in ps and z["runs"][j] not in E.F.SKIP]]; f = lambda r: np.nanmedian(np.nanmean(np.where(np.asarray(r)[:, 5:140, 12:13] > .5, np.asarray(r)[:, 5:140, 13:53], np.nan), 1), 0); r, u, v = f(R), f(G[k]), f(M[k])
    print(k, [("LR"[i//20]+str(i % 20//4+1)+"."+str(i % 4+1), round(float(r[i]), 1), round(float(u[i]), 1), round(float(v[i]), 1)) for i in range(40) if min(abs(u[i]-r[i]), abs(v[i]-r[i])) > 1 and (u[i]-r[i])*(v[i]-r[i]) > 0])
