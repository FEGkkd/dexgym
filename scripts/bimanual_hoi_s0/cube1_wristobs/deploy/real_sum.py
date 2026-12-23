import json, sys, numpy as np
O = sys.argv[1]; R = json.load(open(O+"/stick.json")); e = [r for r in R if "error" in r]; R = [r for r in R if "error" not in r]
g = lambda n, m: "%d/%d" % (sum(r["complete"] for r in R if r["mu"] == m and n in r["name"]), sum(r["mu"] == m and n in r["name"] for r in R))
T = {r["name"]: round(len(np.load(O+"/"+r["name"]+"/hands.npz")["cube"])/50, 1) for r in R if not r["complete"]}
print(sys.argv[2], sys.argv[3], "| friction .5 with real errors", g("real", .5), "| plain", g("plain", .5), "| .65 with real errors", g("real", .65), "| refused", sum(bool(r.get("refused")) for r in R),
      "over5", sum((r.get("lead") or {}).get("first_s") is not None for r in R), "errors", len(e), "| stopped at s", T, flush=True)
