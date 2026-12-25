# deep15.py: robot runs of the from-zero policy k4_15000 (4; two stopped at 4.8 s by the arm limit) against the six of fc_46000 and the simulated runs of both
import sys,json,glob,numpy as np; from pathlib import Path; from multiprocessing import Pool
src=open('phase46.py').read(); exec(src[:src.index('def paths')])
allr=sorted(x.name for x in Path(W+"flip/runs").glob("20261225T*")); A=[r for r in allr if r>"20261225T14"]; B=[r for r in allr if r<"20261225T14"]
gl=lambda k:sorted(glob.glob(f"/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/my_mj[vw]_*/{k}__*/hands.npz"))
def full(x):
    if x is None: return None
    e,l=x; q=np.full((NK,6),np.nan); w=np.full((NK,40),np.nan); n=min(NK,len(l)); 
    q[:n]=e[:n]; w[:n]=l[:n]; return q,w
def rob(r):
    run=Path(W+"flip/runs/"+r); n=int((np.load(run/"stamps.npy")[:714,0]>0).sum()); global NK; keep=NK; NK=min(keep,n)
    try: x=robot(r)
    finally: NK=keep
    return full(x)
def wr(r):  # commanded minus measured arm joints are not comparable (cmd = target); wrist joint 5,6 of the right arm
    run=Path(W+"flip/runs/"+r); return np.degrees(np.load(run/"joints.npy")[:714,:14])
if __name__=="__main__":
    with Pool(8) as p: a=p.map(rob,A); b=p.map(rob,B); sa=[full(x) for x in p.map(sim,gl("k4_15000")) if x is not None]; sb=[full(x) for x in p.map(sim,gl("fc_46000")) if x is not None]
    ea,eb,qa,qb=[np.stack([x[0] for x in v]) for v in (a,b,sa,sb)]; la,lb,wa,wb=[np.stack([x[1] for x in v]) for v in (a,b,sa,sb)]; np.savez(W+"m2/deep15.npz",ea=ea,eb=eb,qa=qa,qb=qb,la=la,lb=lb,wa=wa,wb=wb,A=A,B=B)
    an=lambda e:np.linalg.norm(e[...,3:],axis=-1); mm=lambda e:np.linalg.norm(e[...,:3],axis=-1); print("runs",[r[-6:] for r in A],"| sim finished",len(sa),len(sb))
    print("largest deg in window: robot k4 per run | robot fc46 per run | sim k4 median [95%] | sim fc46 median [95%]")
    for x,y in ((0,2),(2,3.5),(3.5,4.5),(4.5,4.8),(4.8,6.5),(6.5,9),(9,11),(11,14)):
        s=slice(int(x*50),int(y*50)); f=lambda e:["-" if np.isnan(v) else int(round(v)) for v in np.where(np.isnan(an(e)[:,s]).all(1),np.nan,np.nanmax(np.nan_to_num(an(e)[:,s],nan=-1),1))]; g_=lambda e:"%.0f [%.0f]"%tuple(np.percentile(an(e)[:,s].max(1),[50,95])); h=lambda e:[int(round(np.nan_to_num(v,nan=-1).max())) for v in mm(e)[:,s]]
        print("%4.1f-%4.1f"%(x,y),f(ea),"|",f(eb),"|",g_(qa),"|",g_(qb),"| mm",h(ea),"|",h(eb))
    print("rotation error about the block axes (x,y,z long) at t: k4 runs | fc46 median | sim k4 median")
    for t in (3.,3.5,4.,4.2,4.4,4.6,4.76,5.,5.5): k=int(t*50); print("%.2f"%t,[ea[i,k,3:].round(0).tolist() if not np.isnan(ea[i,k,0]) else "-" for i in range(len(A))],"|",np.median(eb[:,k,3:],0).round(0).tolist(),"|",np.median(qa[:,k,3:],0).round(0).tolist())
    J=[wr(r) for r in A+B]; print("right wrist joint 5: swing deg/s before and after the turn-round at 4.5-5.1 s, time from -40 to +40 (ms)")
    for r,q in zip(A+B,J):
        n=int((np.load(W+"flip/runs/"+r+"/stamps.npy")[:714,0]>0).sum()); v=np.gradient(q[:n],axis=0)*50; w=v[225:min(n-1,265),11]; i=np.flatnonzero(w<-40); j=np.flatnonzero(w>40); j=j[j>i[-1]] if len(i) else j; print(" ",r[-6:],"min %.0f max %.0f"%(w.min(),w.max()),"ms",int(20*(j[0]-i[-1])) if len(i) and len(j) else "-","ticks",n)
