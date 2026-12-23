import json, sys
b = dict(noise=1, age_ms=[25, 38], vel=30, slow="fit", cal_mm=4, cal_deg=1.2, bundle=sys.argv[1])
S = dict(r1=[-7, -4, -4, -4, 8, 3.5], r2=[-6.6, -8, -4, -4.6, 8.2, 2.6], r3=[-.5, -1, -4.5, -6.6, 1.2, -9.4]); e = dict(hbias=1, hlag=.04, spin=1)
G = [("real", .5, 4, e), ("plain", .5, 2, {}), ("real", .65, 1, e), ("small", .5, 1, dict(e, size=[48.35, 48.35, 98.27]))]
print(json.dumps([dict(b, name=f"{r}_mu{round(100*m)}_{n}{s}", seed=520+10*s+i, mu=m, start=x, **k) for n, m, c, k in G for s in range(c) for i, (r, x) in enumerate(S.items())]))
