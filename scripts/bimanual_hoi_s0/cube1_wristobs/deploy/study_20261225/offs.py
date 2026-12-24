"""offs.py: is the offset of the hands a property of the robot or an excuse of the fit? Fit it (one EKI-like regression step on the widest rounds) from each policy's robot runs alone, in both simulations."""
import os, sys, numpy as np; os.environ["NW"] = "46"; os.environ["X41"] = "1"; import eki as E, eki_mj as M; np.seterr(all="ignore"); Rb = E.robot(); o0 = None
def one(x, S, ks, al, ph):
    Y = np.concatenate([np.clip(S[k], -E.MAX, E.MAX).reshape(len(x), -1) for k in ks], 1); y = np.concatenate([np.clip(Rb[k][0], -E.MAX, E.MAX).ravel() for k in ks]); s = np.concatenate([Rb[k][1].ravel() for k in ks]); ok = np.isfinite(y) & np.isfinite(Y).all(0); Y, y = Y[:, ok]/s[ok], y[ok]/s[ok]
    A, D = x-x.mean(0), Y-Y.mean(0); N = len(x); G = np.linalg.solve(D@D.T/(N-1)+al*np.eye(N), D@(y-Y).T); x2 = x+(A.T@G/(N-1)).T; return np.median(ph(x2)["offset"], 0).round(1).tolist()
for tag, load, ph in (("GPU kf0", "g", E.phys), ("two-arm mja0", "m", M.phys)):
    n = tag.split()[1]; x = np.load(E.W+n+"_x.npy")
    if load == "g": g = np.load(E.W+n+".npz", allow_pickle=True); m = int(g["m"]); rec = {str(a): g["rec"][i*m:(i+1)*m] for i, a in enumerate(g["names"])}
    else: g = np.load(E.W+n+"_mj.npz"); rec = {k: g[k] for k in Rb}
    S = {k: E.fill(E.feats(rec[k])) for k in Rb}; print(tag, "start", np.median(ph(x)["offset"], 0).round(1).tolist())
    for ks in (["v42"], ["s39"], ["h1"], ["x41"], ["v42", "x41"], ["s39", "h1"], list(Rb)): print("  from %-22s L, R mm" % "+".join(ks), one(x, S, ks, 3., ph))
