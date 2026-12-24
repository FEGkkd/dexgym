"""eki.py init NAME N SEED | eki.py step PREV NEXT ALPHA TAG... : ensemble Kalman inversion (ES-MDA) of the simulated hand against the robot runs.
Unknowns x (standard normal prior) -> physical hand. Observations: medians of the robot runs of v42, s39 (+ first part of h1) and x41 in windows of 0.3 s from 0.2 to 4.4 s: block turn error, block position, wrists, finger load."""
import sys, json, numpy as np; import fit as F; W = "/DATA/dexgym/wristobs/tmp/m2/c/"; M = json.load(open("/DATA/dexgym/wristobs/code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy/measured_hand.json")); ZS = np.minimum(M["zero_sd_deg"], 1.); ADD = np.array([[.6, 4.2, -.2], [-1.6, -.3, -1.5]]); sg = lambda x: 1/(1+np.exp(-x))
SL = dict(hard=1, closer=1, strength=11, mu=11, kfr=1, offset=6, turn=6, zero=40, dead=1, lag=1); K = {}; o = 0
for k, n in SL.items(): K[k] = slice(o, o+n); o += n
NX = o
def phys(x):
    g = lambda k: x[:, K[k]]; return dict(hard=sg(1.5*g("hard")[:, 0]), closer=3*sg(1.2*g("closer")[:, 0]), strength=np.exp(.3*g("strength")[:, :1]+.15*g("strength")[:, 1:]).clip(.3, 2.2), mu=(.4*np.exp(.2*g("mu")[:, :1]+.15*g("mu")[:, 1:])).clip(.2, .65), kfr=np.exp(.2+.3*g("kfr")[:, 0]).clip(.4, 3),
        offset=ADD+2*g("offset").reshape(-1, 2, 3), turn=.7*g("turn").reshape(-1, 2, 3), zero=ZS*g("zero"), dead=(4+.7*g("dead")[:, 0]).clip(0, 7), lag=(.04+.01*g("lag")[:, 0]).clip(.02, .1))
def save(name, x): np.savez(W+name+"_hands.npz", **phys(x)); np.save(W+name+"_x.npy", x)
import os; NW = int(os.environ.get("NW", 14)); KS = np.arange(2, 2+3*NW) if NW < 25 else np.arange(2, 2+3*NW).clip(max=141)   # rec index = 0.1 s, windows of 0.3 s from 0.2 s
def feats(r): r = np.asarray(r, np.float32)[:, KS].reshape(len(r), NW, 3, 53); bad = (r[..., 12:13] < .5) | (np.linalg.norm(r[..., :3], axis=-1, keepdims=True) > 70); r = np.where(bad, np.nan, r); m = np.nanmean(r, 2)[..., np.r_[0:12, 13:53]]; return m
def fill(y):   # after a loss: keep the last value
    y = y.copy()
    for w in range(1, y.shape[1]): b = np.isnan(y[:, w]); y[:, w][b] = y[:, w-1][b]
    return np.nan_to_num(y)
FLOOR = np.r_[np.full(3, 3.), np.full(3, 2.), np.full(6, 1.5), np.full(40, .6)]; MAX = np.r_[np.full(3, 45.), np.full(3, 25.), np.full(6, 25.), np.full(40, 6.)]
def robot():
    z = F.z; out = {}
    PS = (("v42", ["v_42000"]), ("s39", ["s_39000", "h1_39000"]), ("x41", ["x_41000"])) if NW < 25 else (("v42", ["v_42000"]), ("s39", ["s_39000"]), ("h1", ["h1_39000"]))+((("x41", ["x_41000"]),) if os.environ.get("X41") else ())   # whole clip: every policy with its own runs
    for k, ps in PS:
        i = [j for j in range(len(z["runs"])) if z["policy"][j] in ps and z["runs"][j] not in F.SKIP]; m = feats(z["rec"][i]); m = np.stack([fill(q[None])[0] for q in m]); out[k] = (np.nanmedian(m, 0), np.sqrt(np.nanvar(m, 0)/max(len(i)-1, 1)+(FLOOR*2.)**2), len(i))
    return out
def sim(tag):
    f = np.load(W+tag+".npz", allow_pickle=True); m = int(f["m"]); return {str(n): fill(feats(f["rec"][i*m:(i+1)*m])) for i, n in enumerate(f["names"])}
if __name__ == "__main__":
    np.seterr(all="ignore"); np.random.seed(7)
    if sys.argv[1] == "init": save(sys.argv[2], np.random.default_rng(int(sys.argv[4])).normal(size=(int(sys.argv[3]), NX))); print("unknowns", NX); sys.exit()
    prev, nxt, al = sys.argv[2], sys.argv[3], float(sys.argv[4]); R = robot(); x = np.load(W+prev+"_x.npy"); S = sim(prev); Y = np.concatenate([np.clip(S[k], -MAX, MAX).reshape(len(x), -1) for k in R], 1); y = np.concatenate([np.clip(R[k][0], -MAX, MAX).ravel() for k in R]); s = np.concatenate([R[k][1].ravel() for k in R]); ok = np.isfinite(y); Y, y, s = Y[:, ok]/s[ok], y[ok]/s[ok], s[ok]
    print("misfit per observation, median hand %.3f, best 5 %% %.3f" % tuple(np.percentile(np.sqrt(((Y-y)**2).mean(1)), [50, 5])), "| of the ensemble mean %.3f" % np.sqrt(((Y.mean(0)-y)**2).mean()))
    if nxt != "-":
        A, D = x-x.mean(0), Y-Y.mean(0); N = len(x); Cd = D@D.T/(N-1); P = np.random.normal(size=Y.shape)*np.sqrt(al); E = y+P-Y   # work in ensemble space
        G = np.linalg.solve(D@D.T/(N-1)+al*np.eye(N), D@E.T)   # (N, N)
        # K E = Cxy (Cyy + a I)^-1 E = A^T/(N-1) (DD^T/(N-1) + a I)^-1 D E
        x2 = x+(A.T@G/(N-1)).T; save(nxt, x2)
        for k in ("hard", "closer", "strength", "mu", "kfr", "dead", "lag"): v = phys(x2)[k]; print("%-9s" % k, np.percentile(v, [10, 50, 90]).round(2).tolist(), "" if v.ndim == 1 else ("fingers "+str(np.median(v, 0).round(2).tolist())))
        v = phys(x2); print("offset mm L", np.median(v["offset"], 0)[0].round(1), "R", np.median(v["offset"], 0)[1].round(1), "sd", v["offset"].std(0).round(1).tolist(), "turn deg", np.median(v["turn"], 0).round(1).tolist()); print("zero deg", np.median(v["zero"], 0).round(1).tolist())
        if x2.std(0).mean() < .05: print("collapsed")
        print("spread of the unknowns against the prior", x2.std(0).mean().round(2))
