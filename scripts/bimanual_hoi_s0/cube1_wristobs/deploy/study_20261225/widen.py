"""widen.py FROM TO FACTOR SEED: the fitted hands spread FACTOR times as far around their mean (at least the prior's own spread is never exceeded): the harder exam for policies that pass the fitted hands."""
import sys, numpy as np, eki as E; a, b, f = sys.argv[1], sys.argv[2], float(sys.argv[3]); r = np.random.default_rng(int(sys.argv[4])); x = np.load(E.W+a+"_x.npy"); m, s = x.mean(0), x.std(0)
y = m+(x-m)*np.minimum(f, np.maximum(1., 1.3/s)); y = y[r.permutation(len(y))]; E.save(b, y); h = E.phys(y)
for k in ("hard", "closer", "strength", "mu", "kfr", "dead", "lag"): print("%-9s 5 50 95 %%:" % k, np.percentile(h[k], [5, 50, 95]).round(2).tolist())
print("offset sd mm", h["offset"].std(0).round(1).tolist(), "turn sd deg", h["turn"].std(0).round(1).tolist(), "zero sd deg", round(float(h["zero"].std(0).mean()), 2), "| unknowns", s.mean().round(2), "->", y.std(0).mean().round(2))
