# right ring and little finger: command and angle (deg) where they miss the block (run 4 at 4.4-5.6 s, runs 5 and 6 at 7.2-8.0 s), and how close neighbouring fingers are to each other
import sys,os; sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/m2"); from gap46 import *; import mujoco as mj
from gap import m,d,F,adr
z=np.load(W+"tmp/m2/deep46.npz",allow_pickle=True); G=np.degrees(z["C"][:,:,14:]); A=np.degrees(z["J"][:,:,14:]); E=z["E"]; f=lambda v:" ".join("%4.0f"%x for x in v)
def tab(bad,good,ts):
    print("runs",[i+1 for i in bad],"against",[i+1 for i in good]); print("   t | Rring 1-4 command: bad ; good | angle: bad ; good || Rlittle 1-4 command: bad ; good | angle: bad ; good")
    for t in ts:
        k=slice(int(t*50+.5)-1,int(t*50+.5)+2); q=lambda X,r,o:np.median(X[r][:,k,o:o+4].mean(1),0); print("%5.2f |"%t," || ".join(" | ".join(f(q(X,bad,o))+" ; "+f(q(X,good,o)) for X in (G,A)) for o in (32,36)))
tab([3],[0,1,2,4,5],np.arange(4.4,5.7,.2)); tab([4,5],[0,1,2,3],np.arange(7.1,8.05,.1))
def near(r,k):  # smallest distance between neighbouring right fingers (mm)
    d.qpos[adr]=np.r_[z["J"][r,k,:14],z["J"][r,k,14:]+Zr]; mj.mj_kinematics(m,d); ft=np.zeros(6); return [1e3*min(mj.mj_geomDistance(m,d,g,h,.03,ft) for g in F[i] for h in F[i+1]) for i in (6,7,8)]
print("distance index-middle, middle-ring, ring-little (mm):"); [print("  %.1f s"%(k/50),[np.round(near(r,k),0).astype(int).tolist() for r in range(6)]) for k in (240,250,260,370,380,390)]
a=np.load(W+"tmp/m2/gap46.npz"); T=a["T"]; i=list(T); print("contact point on the block (mm in block axes, z along) of right ring / little / middle at 7.5-7.8 s"); [print("  %.1f"%(k/50),[a["ap"][r,i.index(k),8].round(0).astype(int).tolist() for r in range(6)]) for k in (370,375,380,385)]
print("block error at 7.0-7.7 s per run (mm xyz | deg xyz)"); [print("  %.1f"%(k/50),[E[r,k].round(0).astype(int).tolist() for r in range(6)]) for k in (350,360,370,375,380,385)]
