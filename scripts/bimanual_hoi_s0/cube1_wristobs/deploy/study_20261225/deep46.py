# deep46.py: today's robot runs of fc46000 one by one against each other and the simulated runs of the same policy; saves all series for further questions
import sys,json,glob,numpy as np; from pathlib import Path; from multiprocessing import Pool
src=open('phase46.py').read(); exec(src[:src.index('def paths')])
RR=sorted(x.name for x in Path(W+"flip/runs").glob("20261225T*")); FF=sorted(glob.glob("/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/my_mj[vw]_*/fc_46000__*/hands.npz"))
def arm(r):
    run=Path(W+"flip/runs/"+r); c=np.load(run/"cmd.npy")[:714]; j=np.load(run/"joints.npy")[:714]; return c,j
with Pool(6) as p: R=p.map(robot,RR); S=[x for x in p.map(sim,FF) if x is not None]; A=p.map(arm,RR)
E=np.stack([x[0] for x in R]); L=np.stack([x[1] for x in R]); SE=np.stack([x[0] for x in S]); SL=np.stack([x[1] for x in S]); C=np.stack([a[0] for a in A]); J=np.stack([a[1] for a in A]); np.savez(W+"m2/deep46.npz",E=E,L=L,SE=SE,SL=SL,C=C,J=J,runs=RR)
n=lambda a,i:np.linalg.norm(a[...,i],axis=-1); ang=n(E,slice(3,6)); mm=n(E,slice(0,3)); sa=n(SE,slice(3,6)); sm=n(SE,slice(0,3))
print("runs",RR,"sim",len(S)); print("start (frame 0-10): mm xyz, deg xyz"); [print(" ",r[-6:],E[i,:10,:3].mean(0).round(1).tolist(),E[i,:10,3:].mean(0).round(1).tolist()) for i,r in enumerate(RR)]
print("episodes over 20 deg per run (start s, end s, largest, when)")
for i,r in enumerate(RR):
    b=np.r_[0,(ang[i]>20).astype(int),0]; s=np.flatnonzero(np.diff(b)==1); e=np.flatnonzero(np.diff(b)==-1); print(" ",r[-6:],[(round(x/50,2),round(y/50,2),int(ang[i,x:y].max()),round((x+ang[i,x:y].argmax())/50,2)) for x,y in zip(s,e) if y-x>2], "largest mm %.0f at %.2f"%(mm[i].max(),mm[i].argmax()/50))
b=(sa>20); print(" sim: share of runs over 20 deg by window",{f"{a}-{a+1}":round(b[:,a*50:a*50+50].any(1).mean(),2) for a in range(2,14)}); print(" robot same                              ",{f"{a}-{a+1}":int((ang>20)[:,a*50:a*50+50].any(1).sum()) for a in range(2,14)})
print("arm: largest command-joint deg per run",[np.degrees(abs(C[i,:,:14]-J[i,:,:14])).max(0).round(1).max() for i in range(len(RR))],"joint",[int(np.degrees(abs(C[i,:,:14]-J[i,:,:14])).max(0).argmax()) for i in range(len(RR))],"at s",[round(np.degrees(abs(C[i,:,:14]-J[i,:,:14])).max(1).argmax()/50,2) for i in range(len(RR))])
sat=(abs(L)>11.2).mean((1)); print("fingers at the 11.5 deg command limit, share of time, all joints per run",(abs(L)>11.2).mean((1,2)).round(3).tolist(),"sim",round((abs(SL)>11.2).mean(),3)); m=sat.mean(0); sm_=(abs(SL)>11.2).mean((0,1)); o=np.argsort(-m)[:10]; print(" most limited joints (L0-19,R20-39): robot share, sim share",[(("L" if k<20 else "R")+str(k%20),round(m[k],2),round(sm_[k],2)) for k in o])
