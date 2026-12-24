import json,sys
from math import comb
B="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"
def load(n,who):
    o={}
    for g in ("0.7","1"):
        for z in ("32","40"):
            for r in json.load(open(B+f"{n}_x{g}_{z}/stick.json")):
                a,*k=r["name"].split("__")
                if a==who: o[(g,z,*k)]=(r["result"]=="end",round(float(r["ran_s"]),1))
    return o
def cmp(x,y,lab):
    for g in ("0.7","1","all"):
        k=[i for i in x if i in y and (g=="all" or i[0]==g)]; a=sum(x[i][0] and not y[i][0] for i in k); b=sum(y[i][0] and not x[i][0] for i in k); n=a+b
        p=min(1,2*sum(comb(n,i) for i in range(min(a,b)+1))/2**n) if n else 1
        print(lab,"x"+g,f"{sum(x[i][0] for i in k)}/{len(k)} vs {sum(y[i][0] for i in k)}/{len(k)} | only first {a}, only second {b}, p {p:.3f}")
v=load("single43","v42"); c=load("cap28","v42"); cmp(v,c,"v42 cap 30 vs 28")
print("fail times at 28 %:",sorted((i[0],y[1]) for i,y in c.items() if not y[0])); print("at 30 %:",sorted((i[0],y[1]) for i,y in v.items() if not y[0]))
h={}
for n in ("m2h23","m2h123"):
    for g in ("0.7","1"):
        try:
            for r in json.load(open(B+f"{n}_x{g}_{32 if n=='m2h23' else 40}/stick.json")):
                a,*k=r["name"].split("__")
                if a=="h2": h[(g,"32" if n=="m2h23" else "40",*k)]=(r["result"]=="end",0)
        except FileNotFoundError: pass
for t in ("43000","44000"):
    pa,pb=load("pair_"+t,"pa"),load("pair_"+t,"pb"); cmp(h,pa,f"h2 vs pa {t}"); cmp(h,pb,f"h2 vs pb {t}"); cmp(pa,pb,f"pa vs pb {t}")
