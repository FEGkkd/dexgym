"""mj_wide.py FROM TO N SD: hands for the two-arm exam: the fitted mean with a spread of SD prior widths on every unknown (the fit itself collapses to one hand, narrower than the data allow)."""
import sys, numpy as np, eki_mj as M; x = np.load(M.W+sys.argv[1]+"_x.npy"); r = np.random.default_rng(11); n, s = int(sys.argv[3]), float(sys.argv[4]); y = x.mean(0)+s*r.normal(size=(n, x.shape[1])); M.save(sys.argv[2], y); v = M.phys(y)
for k in ("hard", "closer", "strength", "mu", "kfr", "soft", "tors"): print("%-9s" % k, np.percentile(v[k], [5, 50, 95]).round(4).tolist())
print("offset", np.median(v["offset"], 0).round(1).tolist(), "sd", v["offset"].std(0).mean().round(2), "| fitted spread was", x.std(0).mean().round(3))
