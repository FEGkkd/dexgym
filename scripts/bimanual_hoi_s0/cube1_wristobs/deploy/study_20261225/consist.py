"""consist.py KNOWN RAW HANDS: which fitted hands agree with every robot outcome (v42 6/6, h1 9/9 whole clip; s39 0/5; x41 0/2; 12-23 policies 0/7), and what they have in common."""
import sys, numpy as np; W = "/DATA/dexgym/wristobs/tmp/m2/c/"; import fit as F; np.seterr(all="ignore")
z, r, h = np.load(W+sys.argv[1]+".npz", allow_pickle=True), np.load(W+sys.argv[2]+".npz", allow_pickle=True), dict(np.load(W+sys.argv[3]+"_hands.npz")); m = int(z["m"]); N = [str(x) for x in z["names"]]; g = {k: z["good"][i*m:i*m+m] for i, k in enumerate(N)}; at = {k: z["at"][i*m:i*m+m]/50 for i, k in enumerate(N)}
for i, k in enumerate(r["names"]): g[str(k)] = r["good"][i*m:i*m+m]
print("per policy", {k: round(100*v.mean()) for k, v in g.items()}); old = ~g["b12000"] & ~g["b15000"] & ~g["f19000"] & ~g["g20000"] & ~g["g21000"]
c = {"v42": g["v42"], "h1": g["h1"], "v42+h1": g["v42"] & g["h1"], "v42+h1, s39 lost": g["v42"] & g["h1"] & ~g["s39"], "v42+h1, s39+x41 lost": g["v42"] & g["h1"] & ~g["s39"] & ~g["x41"], "v42, s39+x41 lost": g["v42"] & ~g["s39"] & ~g["x41"], "v42+h1, all old lost": g["v42"] & g["h1"] & old}
for k, v in c.items(): print("%-26s %3d hands | on them:" % (k, v.sum()), {n: round(100*g[n][v].mean()) for n in N if v.sum()})
f = lambda s: np.round([h["hard"][:m][s].mean(), h["closer"][:m][s].mean(), h["strength"][:m][s].mean(), h["mu"][:m][s].mean(), h["kfr"][:m][s].mean(), h["dead"][:m][s].mean(), h["lag"][:m][s].mean()], 2)
s = c["v42+h1"]; print("hard closer strength mu kfr dead lag: v42+h1", f(s), "others", f(~s)); 
for k, a in (("offset L", h["offset"][:m, 0]), ("offset R", h["offset"][:m, 1]), ("turn L", h["turn"][:m, 0]), ("turn R", h["turn"][:m, 1]), ("strength", h["strength"][:m]), ("mu", h["mu"][:m]), ("zero", h["zero"][:m])): print(k, "v42+h1", a[s].mean(0).round(1).tolist(), "| others", a[~s].mean(0).round(1).tolist())
