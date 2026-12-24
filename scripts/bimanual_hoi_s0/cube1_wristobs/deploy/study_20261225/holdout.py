"""holdout.py HANDS TAG M: the policies of 2026-12-23, never used in the fit, on the fitted hands. raw = as they ran on the robot: no correction in the
inference, so the measured finger zeros and the hands' offset come on top; and the known policies on the same hands without that."""
import sys, json, numpy as np; W = "/DATA/dexgym/wristobs/tmp/m2/c/"; src, tag, m = sys.argv[1], sys.argv[2], int(sys.argv[3])
S = "/DATA/dexgym/wristobs/code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy/measured_hand.json"; M = json.load(open(S)); h = dict(np.load(W+src+"_hands.npz"))
r = {k: v.copy() for k, v in h.items()}; r["zero"] = r["zero"]+np.array(M["zero_deg"]); r["offset"] = r["offset"]+np.array([[.15, 1.4, 2.15], [-.15, -1.4, -2.15]]); np.savez(W+tag+"_raw_hands.npz", **r)
old = [("b12000", "b_12000"), ("b15000", "b_15000"), ("f19000", "f_19000"), ("g20000", "g_20000"), ("g21000", "g_21000")]
json.dump({"m": m, "seed": 400, "hands": tag+"_raw_hands.npz", "start": [0, 6, 0, 8], "groups": [{"name": k, "nets": [[0, v]]} for k, v in old]}, open(W+tag+"_raw.json", "w"))
