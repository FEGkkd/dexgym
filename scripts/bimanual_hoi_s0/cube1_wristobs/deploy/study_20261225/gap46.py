# distance finger - block (mm) over time for today's six robot runs, and for simulated runs of the same policy
import sys,os,glob,json,numpy as np; sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/m3/a"); os.chdir("/DATA/dexgym/wristobs/tmp/m3/a")
import gap as GP; from gap import gaps,W; from multiprocessing import Pool; from pathlib import Path
src=open(W+'tmp/m2/phase46.py').read(); ns={}; exec(src[:src.index('def paths')],ns); C=ns['C']; g=ns['g']; IR=ns['IR']; sym=ns['sym']; ref=ns['ref']; Rot=ns['Rot']
cor=json.load(open(W+"tmp/flip/runs/pose_input.json"))["correction"]; Zr=np.radians(cor["zero_deg"]); off=np.array(cor["hands_mm"])
RR=sorted(x.name for x in Path(W+"tmp/flip/runs").glob("20261225T*")); T=np.r_[np.arange(60,185,10),np.arange(190,320,10),np.arange(350,435,5)]
q7=lambda M: np.r_[M[:3,3],Rot.from_matrix(M[:3,:3]).as_quat()]
def rob(r):
    run=Path(W+"tmp/flip/runs/"+r); t0=json.loads((run/"meta.json").read_text())["t0"]; P=np.load(run/"poses.npy"); P=P[P[:,0]!=0]; t=P[:,0]/1e9; st=(np.load(run/"stamps.npy")[:714,0]-t0)/1e9; J=np.load(run/"joints.npy")
    x=[g.reference_camera@C.mat(p) for p in P[:,2:]]; s=min(sym,key=lambda s:C.angle((IR[0]@x[8]@s)[:3,:3]))
    X=[gaps(J[k,:14],J[k,14:]+Zr,q7(x[min(np.searchsorted(t,st[k]),len(x)-1)]@s),off) for k in T]; return np.stack([a[0] for a in X]),np.stack([a[1] for a in X])
def simu(f):
    d=os.path.dirname(f); z=np.load(f); h=z["hands"]; c=z["cube"]
    if len(c)<700 or not os.path.exists(d+"/arms.npy"): return None
    a=np.load(d+"/arms.npy"); k0=np.linspace(0,len(a)-1,len(c)+1).astype(int)[1:]; M=[C.mat(p) for p in c]; s=min(sym,key=lambda s:C.angle((IR[0]@M[5]@s)[:3,:3])); X=[gaps(a[k0[k],14:28],h[k,40:80],q7(M[k]@s),np.zeros((2,3))) for k in T]; return np.stack([x[0] for x in X]),np.stack([x[1] for x in X])
if __name__=="__main__":
    FF=sorted(glob.glob(W+"code/artifacts/cube_new1/sim2sim/my_mjw_*/fc_46000__*/hands.npz"))[::3]
    with Pool(8) as p: R=p.map(rob,RR); S=[x for x in p.map(simu,FF) if x is not None]
    a=np.stack([x[0] for x in R]); ap=np.stack([x[1] for x in R]); b=np.stack([x[0] for x in S]) if S else np.full((1,)+a.shape[1:],np.nan); bp=np.stack([x[1] for x in S]) if S else None; np.savez(W+"tmp/m2/gap46.npz",a=a,b=b,ap=ap,bp=bp if S else 0,T=T); print("sim runs with arms",len(S),"of",len(FF),os.listdir(os.path.dirname(FF[0]))[:8])
    names="Lth Lin Lmi Lri Lli Rth Rin Rmi Rri Rli".split(); f=lambda v:"".join("%4.0f"%x for x in v)
    print("   t |"," ".join(names)," run 4 | median of the others | sim median")
    for i,k in enumerate(T):
        if k<320: o=[j for j in range(len(RR)) if j!=3]; print("%5.1f |"%(k/50),f(a[3,i]),"|",f(np.median(a[o,i],0)),"|",f(np.median(b[:,i],0)))
    print("   t | runs 5,6 | runs 1-4 | sim")
    for i,k in enumerate(T):
        if k>=350: print("%5.1f |"%(k/50),f(a[4,i]),"|",f(a[5,i]),"|",f(np.median(a[:4,i],0)),"|",f(np.median(b[:,i],0)))
