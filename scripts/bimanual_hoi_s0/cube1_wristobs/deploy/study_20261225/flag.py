# how late every finger joint follows its command, robot (all 10 recorded runs of 12-25) against the simulated fitted hands with the same policy: best shift in ms over controls 60-690 on the joint's movement (mean removed), slope of the movement, rms rest
import numpy as np,glob,os,json; F="/DATA/dexgym/wristobs/tmp/flip/runs/"; B="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"
def fit(c,r,lo=60):
    n=min(len(c),len(r)); hi=n-5; t=np.arange(lo,hi); best=[]
    for s in np.arange(0,10.1,.5):
        x=np.interp(t-s,np.arange(n),c[:n]); y=r[lo:hi]; X=np.c_[x-x.mean()]; k=(X[:,0]@(y-y.mean()))/max(X[:,0]@X[:,0],1e-9); best.append((np.sqrt(np.mean((y-y.mean()-k*X[:,0])**2)),s*20,k))
    return min(best)
def fast(c,r):   # same but only where the command moves faster than 20 deg/s
    n=min(len(c),len(r)); v=np.abs(np.gradient(c[:n]))*50; t=np.arange(60,n-5); t=t[v[60:n-5]>20]
    if len(t)<25: return None
    best=[]
    for s in np.arange(0,10.1,.5):
        x=np.interp(t-s,np.arange(n),c[:n]); d=r[t]-x; best.append((np.sqrt(np.mean((d-d.mean())**2)),s*20))
    return min(best)
R=[r for r in "20261225T131022 20261225T131221 20261225T131343 20261225T131457 20261225T131628 20261225T131755".split()]
rb=[(np.degrees(np.load(F+r+"/cmd.npy")[:700,14:54]),np.degrees(np.load(F+r+"/joints.npy")[:700,14:54])) for r in R]
sm=[]
for f in sorted(glob.glob(B+"my_mj?_*/fc_46000__*/hands.npz"))[::6]:
    h=np.degrees(np.load(f)["hands"]); 
    if len(h)>=700: sm.append((h[:700,:40],h[:700,40:80]))
print("robot runs",len(rb),"sim",len(sm)); N="th in mi ri li".split()
for s,o in (("L",0),("R",20)):
    for f in range(5):
        row=[]
        for j in range(4):
            i=o+4*f+j; a=[fast(c[:,i],r[:,i]) for c,r in rb]; b=[fast(c[:,i],r[:,i]) for c,r in sm]; a=[x for x in a if x]; b=[x for x in b if x]
            row.append("%s"%("  -  " if not a or not b else "%3.0f/%3.0f ms rest %.1f/%.1f"%(np.median([x[1] for x in a]),np.median([x[1] for x in b]),np.median([x[0] for x in a]),np.median([x[0] for x in b]))))
        print(s+N[f],"robot/sim:"," | ".join(row))
