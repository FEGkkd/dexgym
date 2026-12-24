"""miss.py: which property of the simulated hand makes the block miss the second roll (turn z below -20 deg at 4.6-5.2 s) as in 9 of 14 robot runs? First, widest rounds of both fits."""
import os, sys, glob, numpy as np; os.environ["NW"] = "46"; os.environ["X41"] = "1"; import eki as E, eki_mj as M; np.seterr(all="ignore")
def show(tag, v, rec):
    y = np.nanmedian(rec[:, 46:53, 2], 1); on = np.isfinite(y) & (np.asarray(rec)[:, 50, 12] > .5) & (np.abs(y) < 90); b = y[on] < -20; print("\n%s: %d hands, missed %.0f %%" % (tag, on.sum(), 100*b.mean())); out = []
    for k, a in v.items():
        a = np.asarray(a, float); a = a.reshape(len(a), -1)[on]
        for c in range(a.shape[1]):
            if a[:, c].std() < 1e-9 or b.sum() < 4: continue
            t = (a[b, c].mean()-a[~b, c].mean())/np.sqrt(a[b, c].var()/b.sum()+a[~b, c].var()/(~b).sum()); q = np.quantile(a[:, c], [.33, .67]); out.append((abs(t), "%-10s[%d] t %5.1f | missed %% low/mid/high third: %3.0f %3.0f %3.0f | thirds at %.3g %.3g" % (k, c, t, 100*b[a[:, c] <= q[0]].mean(), 100*b[(a[:, c] > q[0]) & (a[:, c] < q[1])].mean(), 100*b[a[:, c] >= q[1]].mean(), *q)))
    print("\n".join(s for _, s in sorted(out, reverse=True)[:9]))
for tag in ("mja0", "mja1"):
    try: r = np.load(M.W+tag+"_mj.npz"); x = np.load(M.W+tag+"_x.npy"); show("two-arm "+tag, M.phys(x), np.concatenate([r["h1"]])); 
    except Exception as e: print(tag, repr(e)[:200])
for tag in ("kf0", "kf1"):
    try: g = np.load(E.W+tag+".npz", allow_pickle=True); m = int(g["m"]); i = [str(n) for n in g["names"]].index("h1"); show("GPU "+tag, E.phys(np.load(E.W+tag+"_x.npy")), g["rec"][i*m:(i+1)*m])
    except Exception as e: print(tag, repr(e)[:200])
