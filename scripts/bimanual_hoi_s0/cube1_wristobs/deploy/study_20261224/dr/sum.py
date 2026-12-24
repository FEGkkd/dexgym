# sum.py: every cell against its base on the same robots (paired); sensitivity.csv
import numpy as np,glob,os,csv,re
from math import comb
R="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim"; P={}
def one(f):
    e=np.load(f)["err"]; return dict(ok=bool(len(e)>=714 and np.median(e[-5:,1])<=30 and e[-5:,0].max()<60),t=len(e)/50,med=float(np.median(e[100:,1])) if len(e)>120 else np.nan)
def add(k,n,f):
    try: P.setdefault(k,{})[n]=one(f)
    except Exception: pass
for f in glob.glob(R+"/dr_*/*/hands.npz"):
    d,n=f.split("/")[-3:-1]; q=n.split("__")
    if len(q)==3: m=re.match(r"(\w+)_(\d+)_x([\d.]+)$",q[2]); add((m[1],m[2],m[3],q[1]),q[0],f)
    else: m=re.match(r"dr_(\w+?_\w+?)_(\d+)_x([\d.]+)_([\d-]+?)_(\w+)$",d); add((m[1],m[2],m[3],m[5]),q[0],f)
for f in glob.glob(R+"/e_new1_*/*/hands.npz"):   # the standard exam is the base (same cases)
    d,n=f.split("/")[-3:-1]; m=re.match(r"e_(\w+?_\w+?)_(\d+)_x([\d.]+)_(\d+)$",d); add((m[1],m[2],m[3],"base"),n,f)
def p2(b,c):
    n=b+c; k=min(b,c); return min(1.,2*sum(comb(n,j) for j in range(k+1))/2**n) if n else 1.
rows=[]
for (r,i,g,n),v in P.items():
    if n=="base" and not any(k[:3]==(r,i,g) and k[3]!="base" for k in P): continue
    b=P.get((r,i,g,"base"),{}); k=[x for x in v if x in b]; lost=sum(b[x]["ok"] and not v[x]["ok"] for x in k); won=sum(v[x]["ok"] and not b[x]["ok"] for x in k); bad=[v[x]["t"] for x in v if not v[x]["ok"]]
    rows.append([r,i,g,n,len(v),sum(v[x]["ok"] for x in v),sum(b[x]["ok"] for x in k),lost,won,round(p2(lost,won),3),round(float(np.nanmedian([v[x]["med"] for x in v])),1),round(float(np.median(bad)),1) if bad else "",round(100*sum(v[x]["ok"] for x in v)/len(v))])
rows.sort(key=lambda x:(x[0],x[2],x[3]!="base",x[12]))
H=["run","iter","friction_x","changed","runs","success","base_same_robots","lost","won","p_paired","median_deg_off","median_s_of_failures","percent"]
w=csv.writer(open("/DATA/dexgym/wristobs/tmp/dr/sensitivity.csv","w")); w.writerow(H); w.writerows(rows); print(" ".join(H)); [print(*x) for x in rows]
