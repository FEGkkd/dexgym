import sys, numpy as np; W = "/DATA/dexgym/wristobs/tmp/m2/c/"; k = np.load(W+"vkc.npz", allow_pickle=True); h = dict(np.load(W+"kc5_hands.npz")); m = int(k["m"]); N = [str(x) for x in k["names"]]
X = {n: h[n][:m].reshape(m, -1) for n in h}; names = [f"{n}{j}" if X[n].shape[1] > 1 else n for n in X for j in range(X[n].shape[1])]; X = np.concatenate([X[n] for n in X], 1); X = np.c_[X, k["start"][:m]] if k["start"].ndim == 2 else X; names += [f"start{j}" for j in range(X.shape[1]-len(names))]; Z = (X-X.mean(0))/X.std(0).clip(1e-9)
for p in ("v42", "h1", "s39", "fa44", "fc46"):
    i = N.index(p); a = k["at"][i*m:i*m+m]/50
    for lo, hi in ((0, 5.8), (5.8, 99)):
        s = (a < 0) | (a >= lo); y = ((a >= lo) & (a < hi)).astype(float)[s]
        if y.sum() < 15: continue
        A = Z[s]; w = np.linalg.solve(A.T@A+30*np.eye(A.shape[1]), A.T@(y-y.mean())); r = 1-((y-y.mean()-A@w)**2).sum()/((y-y.mean())**2).sum(); o = np.argsort(-abs(w))[:9]; print(f"{p} lost {lo}-{hi} s: {int(y.sum())} of {len(y)}, explained {r:.2f}:", "  ".join(f"{names[j]} {w[j]:+.2f}" for j in o))
i = N.index("v42"); a = k["at"][i*m:i*m+m]/50; print("v42 loss times", np.histogram(a[a > 0], np.arange(0, 15))[0], "kinds", np.bincount(k["kind"][i*m:i*m+m][a > 5.8]))
