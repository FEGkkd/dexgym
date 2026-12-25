# distance finger - block (mm) over time for today's six robot runs, and for simulated runs of the same policy
import sys,os,glob,json,numpy as np; sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/m3/a"); os.chdir("/DATA/dexgym/wristobs/tmp/m3/a")
import gap as GP; from gap import gaps,W; from multiprocessing import Pool; from pathlib import Path
src=open(W+'tmp/m2/phase46.py').read(); ns={}; exec(src[:src.index('def paths')],ns); C=ns['C']; g=ns['g']; IR=ns['IR']; sym=ns['sym']; ref=ns['ref']; Rot=ns['Rot']
cor=json.load(open(W+"tmp/flip/runs/pose_input.json"))["correction"]; Zr=np.radians(cor["zero_deg"]); off=np.array(cor["hands_mm"])
RR=sorted(x.name for x in Path(W+"tmp/flip/runs").glob("20261225T*")); T=np.r_[np.arange(130,236,7),np.arange(245,330,10),np.arange(370,425,8)]
q7=lambda M: np.r_[M[:3,3],Rot.from_matrix(M[:3,:3]).as_quat()]
def rob(r):
    run=Path(W+"tmp/flip/runs/"+r); t0=json.loads((run/"meta.json").read_text())["t0"]; P=np.load(run/"poses.npy"); P=P[P[:,0]!=0]; t=P[:,0]/1e9; st=(np.load(run/"stamps.npy")[:714,0]-t0)/1e9; J=np.load(run/"joints.npy")
    x=[g.reference_camera@C.mat(p) for p in P[:,2:]]; s=min(sym,key=lambda s:C.angle((IR[0]@x[8]@s)[:3,:3]))
    n=int((np.load(run/"stamps.npy")[:714,0]>0).sum()); X=[(np.full(10,np.nan),) if k>=n-1 else gaps(J[k,:14],J[k,14:]+Zr,q7(x[min(np.searchsorted(t,st[k]),len(x)-1)]@s),off) for k in T]; return np.stack([a[0] for a in X])
def simu(f):
    d=os.path.dirname(f); z=np.load(f); h=z["hands"]; c=z["cube"]
    if len(c)<700 or not os.path.exists(d+"/arms.npy"): return None
    a=np.load(d+"/arms.npy"); k0=np.linspace(0,len(a)-1,len(c)+1).astype(int)[1:]; M=[C.mat(p) for p in c]; s=min(sym,key=lambda s:C.angle((IR[0]@M[5]@s)[:3,:3])); X=[gaps(a[k0[k],14:28],h[k,40:80],q7(M[k]@s),np.zeros((2,3))) for k in T]; return np.stack([x[0] for x in X]),np.stack([x[1] for x in X])
if __name__=="__main__":
    FF=sorted(glob.glob(W+"code/artifacts/cube_new1/sim2sim/my_mjw_*/k4_15000__*/hands.npz"))[::4]
    with Pool(8) as p: R=np.stack(p.map(rob,RR)); S=[x[0] for x in p.map(simu,FF) if x is not None]
    S=np.stack(S); np.savez(W+"tmp/m2/gap15.npz",R=R,S=S,T=T,RR=RR); a=np.array([r>"20261225T14" for r in RR]); f=lambda v:"".join("%4.0f"%x for x in v); print("sim",len(S)); print("   t | Lth Lin Lmi Lri Lli Rth Rin Rmi Rri Rli : k4 robot median | fc46 robot median | k4 sim median   (mm from the block)")
    for i,k in enumerate(T): print("%5.2f |"%(k/50),f(np.nanmedian(R[a,i],0)),"|",f(np.nanmedian(R[~a,i],0)),"|",f(np.median(S[:,i],0)))
    print("right ring, little per k4 run at 4.2-4.9 and 7.4-8.3 s"); [print("%5.2f"%(k/50),[R[j,i,8:].round(0).tolist() for j in np.flatnonzero(a)]) for i,k in enumerate(T) if 205<=k<=245 or k>=370]
