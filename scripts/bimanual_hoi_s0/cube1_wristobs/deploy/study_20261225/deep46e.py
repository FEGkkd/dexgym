# which simulated conditions show the two robot events: right end lifted >12 mm at 7.7-8.9 s; >25 deg behind at 4.8-6 s
import sys,json,glob,os,numpy as np; from pathlib import Path
src=open('deep46c.py').read(); exec(src[:src.index('with Pool')])
def one(f):
    x=sim(f)
    if x is None:
        z=np.load(f); c=z["cube"]; return ("lost",len(c)/50)
    ev=x[0]; e=ends(ev); a=np.linalg.norm(ev[:,3:],axis=1); return (float(e[385:445,0,2].max()),float(a[240:300].max()),float(a[205:235].max()),float(e[380:450,1,2].min()))
B="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"; G={"fitted hands mjw+mjv":glob.glob(B+"my_mj[vw]_*/fc_46000__*/hands.npz")}
for g in ("0.7","1"): G["old exam friction x"+g]=glob.glob(B+f"fc_46000_x{g}_*/*/hands.npz")
for n in sorted(set(os.path.basename(os.path.dirname(os.path.dirname(f))) for f in glob.glob(B+"*/fc_46000*/hands.npz")))[:12]: print("group",n)
with Pool(8) as p:
    for k,fs in G.items():
        r=p.map(one,sorted(fs)); ok=np.array([x for x in r if x[0]!="lost"]); 
        if not len(ok): print(k,len(fs),"nothing"); continue
        print(f"{k}: {len(fs)} runs, finished {len(ok)} | right end lifted >12 mm {(ok[:,0]>12).mean():.2f}, max {ok[:,0].max():.0f} | 4.8-6 s >25 deg {(ok[:,1]>25).mean():.2f}, max {ok[:,1].max():.0f} | 4.1-4.7 s >18 deg {(ok[:,2]>18).mean():.2f} | left end lowest median {np.median(ok[:,3]):.0f} | lost at",[round(x[1],1) for x in r if x[0]=="lost"])
print("robot: lifted >12 mm 2 of 6 | 4.8-6 s >25 deg 1 of 6 | 4.1-4.7 s >18 deg 5 of 6")
