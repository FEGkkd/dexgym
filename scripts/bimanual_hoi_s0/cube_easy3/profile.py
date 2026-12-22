"""Error along the clip for the undisturbed cases of a robust_suite result: profile.py RESULT.json..."""
import json, sys
import numpy as np
for path in sys.argv[1:]:
    rows = [r for r in json.load(open(path))["rows"] if r["family"] == "nominal"]
    n = max(len(r["trace"]) for r in rows)
    m = np.full((len(rows), n, 3), np.nan)
    for i, r in enumerate(rows):
        m[i, :len(r["trace"])] = r["trace"]
    print(path.split("/")[-1], sum(r["complete"] for r in rows), "of", len(rows), "undisturbed runs complete")
    print("control rotation(deg) position(mm) finger gap(rad)")
    for i in range(0, n, 10):
        a = m[:, i:i + 10]
        print(f"{i*5:4d} {np.nanmean(a[..., 1]):5.1f} {np.nanmean(a[..., 0]):5.1f} {np.nanmax(a[..., 2]):.2f}")
