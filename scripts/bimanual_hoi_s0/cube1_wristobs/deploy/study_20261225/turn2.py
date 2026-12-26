"""turn2.py GPU_TAG MJ_TAG: the second turn (3.2-6.4 s) of h1/s39 (same network until 5.8 s): block about each axis, wrists, finger loads, robot against both simulations every 0.2 s."""
import os, sys, numpy as np; os.environ["NW"] = "46"; os.environ["X41"] = "1"; import eki as E; np.seterr(all="ignore"); z = E.F.z; g = np.load(E.W+sys.argv[1]+".npz", allow_pickle=True); m = int(g["m"]); N = [str(n) for n in g["names"]]; M = np.load(E.W+sys.argv[2]+"_mj.npz"); T = range(26, 66, 2)
J = [j for j in range(len(z["runs"])) if z["policy"][j] in ("h1_39000", "s_39000") and z["runs"][j] not in E.F.SKIP]; R = z["rec"][J]; i = N.index("h1"); G = g["rec"][i*m:(i+1)*m]; V = M["h1"]; f = lambda a: " ".join("%4.0f" % x for x in a); print("%-14s" % "s", " ".join("%4.1f" % (t/10) for t in T))
for q, c in [("turn z", 2), ("turn x", 0), ("turn y", 1), ("wristL z", 8), ("wristL x", 6), ("wristL y", 7), ("wristR x", 9), ("wristR y", 10), ("wristR z", 11)]:
    print("%-9s robot" % q, f([np.nanmedian(R[:, t, c]) for t in T])); print("%-9s GPU  " % "", f([np.nanmedian(G[:, t, c]) for t in T])); print("%-9s two  " % "", f([np.nanmedian(V[:, t, c]) for t in T]))
print("\neach robot run, turn z:")
for r, j in zip(R, J): print(str(z["runs"][j])[4:], str(z["policy"][j])[:3], f([r[t, 2] for t in T]))
print("GPU hands with turn z below -20 at 5.0 s: %.0f %%, two-arm %.0f %%" % (100*np.nanmean(G[:, 50, 2] < -20), 100*np.nanmean(V[:, 50, 2] < -20)))
d = np.nanmedian(R[:, 36:50, 13:53], 0)-np.nanmedian(G[:, 36:50, 13:53], 0); a = np.nanmedian(np.nanmean(R[:, 36:50, 13:53], 1), 0); b = np.nanmedian(np.nanmean(G[:, 36:50, 13:53], 1), 0); c = np.nanmedian(np.nanmean(V[:, 36:50, 13:53], 1), 0); o = np.argsort(-np.minimum(abs(a-b), abs(a-c)))[:12]
print("finger command minus reading 3.6-5.0 s, robot / GPU / two:", [("LR"[k//20]+str(k % 20//4+1)+"."+str(k % 4+1), round(float(a[k]), 1), round(float(b[k]), 1), round(float(c[k]), 1)) for k in o])
