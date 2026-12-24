"""fit.py TAG...: which simulated hands behave like the robot with four policies at once (approximate Bayesian computation).
Misfit of a hand and a policy = rms over 0.5 s windows of (simulated - robot median) / scale, for block turn error (3 components), block position (3), wrists (6); windows after a block was lost count as a fixed large difference when only one of the two lost it."""
import sys, json, numpy as np; W = "/DATA/dexgym/wristobs/tmp/"
PRN = ["hard", "closer", "strength", "thumb_str", "mu", "thumb_mu", "kfr", "lx", "ly", "lz", "rx", "ry", "rz", "zero"]
SKIP = {"20261224T163538", "20261224T202642", "20261224T161024"}   # localisation gap with swapped ends; stopped after 9 steps
z = np.load(W+"ruler/robot.npz"); KEY = {"v42": "v_42000", "s39": "s_39000", "x41": "x_41000", "h1": "h1_39000"}
def windows(rec):   # n x 143 x 53 -> n x 28 windows x 53 mean, and lost flag per window
    r = np.asarray(rec, np.float32)[:, :140]; on = r[..., 12] > .5; bad = np.linalg.norm(r[..., :3], axis=-1) > 60; lost = np.maximum.accumulate(~on | bad, 1); r = np.where(lost[..., None], np.nan, r)
    w = r.reshape(len(r), 28, 5, -1); n = (~lost).reshape(len(r), 28, 5).sum(2); m = np.nansum(w, 2)/np.maximum(n, 1)[..., None]; m[n < 3] = np.nan; return m, n < 3
SC = np.r_[np.full(3, 6.), np.full(3, 4.), np.full(6, 3.)]
def robot():
    o = {}
    for k, p in KEY.items():
        i = [j for j in range(len(z["runs"])) if z["policy"][j] == p and z["runs"][j] not in SKIP]; m, l = windows(z["rec"][i]); o[k] = (m, l, z["runs"][i])
        # 39000 ran alone and as the first part of the joined policy: same network up to control 290 (5.8 s)
    a, b = o["s39"], o["h1"]; m = np.concatenate([a[0], np.where(np.arange(28)[None, :, None] < 11, b[0], np.nan)]); l = np.concatenate([a[1].astype(float), np.where(np.arange(28)[None] < 11, b[1], np.nan)]); o["s39"] = (m, l, None); return o
def misfit(sim, lost, rob, sl=slice(0, 28)):
    m, l = rob[0][:, sl, :12], rob[1][:, sl]; med = np.nanmedian(m, 0); sd = np.nan_to_num(np.nanstd(m, 0)); fl = np.nanmean(l, 0); s = np.sqrt(SC**2+sd**2)
    d = ((sim[:, sl, :12]-med)/s)**2; d = np.nanmean(np.minimum(d, 25.), -1)   # per window
    both = lost[:, sl] & (fl > .5)[None]; one = np.abs(lost[:, sl].astype(float)-fl[None]); d = np.where(both, 0., np.where(lost[:, sl] | (fl > .5)[None], 0., np.nan_to_num(d)))
    return np.sqrt(np.nanmean(d+9.*one, 1))
def load(tags):
    th, X = [], {}
    for t in tags:
        f = np.load(W+"m2/c/"+t+".npz", allow_pickle=True); m = int(f["m"]); th.append(f["theta"]); rec = f["rec"]
        for i, n in enumerate(f["names"]): X.setdefault(str(n), []).append(windows(rec[i*m:(i+1)*m]))
    return np.concatenate(th), {k: (np.concatenate([a[0] for a in v]), np.concatenate([a[1] for a in v])) for k, v in X.items()}
if __name__ == "__main__":
    R = robot(); th, X = load(sys.argv[1:]); np.seterr(all="ignore"); D = {k: misfit(*X[k], R[k]) for k in X}; J = np.sqrt(np.mean([D[k]**2 for k in D], 0)); n = len(J); print(n, "hands; misfit of each policy, median and best 3 %:", {k: (round(float(np.median(v)), 2), round(float(np.percentile(v, 3)), 2)) for k, v in D.items()}, "joint", np.percentile(J, [0, 1, 3, 10, 50]).round(2))
    lo, hi = th.min(0), th.max(0); q = lambda a: " ".join("%5.2f" % x for x in np.percentile(a, [10, 50, 90]))
    print("%-10s %-19s" % ("", "prior 10 50 90")+"".join(" | %-17s" % k for k in ["ALL best 3 %"]+list(D)))
    best = {"ALL": np.argsort(J)[:max(20, n*3//100)], **{k: np.argsort(v)[:max(20, n*3//100)] for k, v in D.items()}}
    for i, p in enumerate(PRN): print("%-10s %-19s" % (p, q(th[:, i]))+"".join(" | %s" % q(th[b, i]) for b in best.values()))
    f = lambda a, b=0: np.linalg.norm(a[..., b:b+3], axis=-1)
    for k in X:
        b = best["ALL"]; print(k, "turn error deg per 0.5 s from 2.0"); print("  robot     ", "".join("%4.0f" % x for x in np.nanmedian(f(R[k][0]), 0)[4:])); print("  best hands", "".join("%4.0f" % x for x in np.nanmedian(f(X[k][0][b]), 0)[4:])); print("  all hands ", "".join("%4.0f" % x for x in np.nanmedian(f(X[k][0]), 0)[4:]))
        print("  lost robot", "".join("%4.0f" % (100*x) for x in np.nanmean(R[k][1], 0)[4:])); print("  best hands", "".join("%4.0f" % (100*x) for x in X[k][1][b].mean(0)[4:])); print("  all hands ", "".join("%4.0f" % (100*x) for x in X[k][1].mean(0)[4:]))
