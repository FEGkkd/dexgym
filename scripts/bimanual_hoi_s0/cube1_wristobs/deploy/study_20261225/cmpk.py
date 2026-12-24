"""cmpk.py TAG...: median turn error of the block (deg) 2.0 to 4.4 s and its main component, robot against simulated hands."""
import sys, numpy as np, eki as E, fit as F; np.seterr(all="ignore"); z = F.z; f = lambda a: "".join("%4.0f" % v for v in a); T = np.arange(20, 45, 2); print("s         "+"".join("%4.1f" % (t/10) for t in T))
def cur(r): r = np.asarray(r, np.float32); a = np.linalg.norm(r[..., :3], axis=-1); a[r[..., 12] < .5] = np.nan; return a
for k, ps in (("v42", ["v_42000"]), ("s39", ["s_39000", "h1_39000"]), ("x41", ["x_41000"])):
    i = [j for j in range(len(z["runs"])) if z["policy"][j] in ps and z["runs"][j] not in F.SKIP]; print("%-4s robot " % k, f(np.nanmedian(cur(z["rec"][i]), 0)[T]), "  z", f(np.nanmedian(z["rec"][i][..., 2], 0)[T]), "| right wrist z mm", f(np.nanmedian(z["rec"][i][..., 11], 0)[T]))
    for t in sys.argv[1:]:
        g = np.load(E.W+t+".npz", allow_pickle=True); m = int(g["m"]); n = [str(x) for x in g["names"]].index(k); r = g["rec"][n*m:(n+1)*m]; print("%-10s" % t, f(np.nanmedian(cur(r), 0)[T]), "  z", f(np.nanmedian(np.asarray(r[..., 2], float), 0)[T]), "| right wrist z mm", f(np.nanmedian(np.asarray(r[..., 11], float), 0)[T]))
