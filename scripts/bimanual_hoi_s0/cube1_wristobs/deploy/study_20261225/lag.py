# right wrist: how far the arm is behind the policy's wrist command, 6.9-7.8 s and over the whole run, robot against simulation, both as the controller reads its own joints; plus index MCP joint behind its command
import os,sys; os.environ.setdefault("MUJOCO_GL","egl"); sys.argv=["x","none"]
import numpy as np
s=open("/DATA/dexgym/wristobs/tmp/m2/liftvid.py").read(); exec(s[:s.index('if __name__')])
R="20261225T131022 20261225T131221 20261225T131343 20261225T131457 20261225T131628 20261225T131755".split(); ZI=np.degrees(Zr)[24:28]
def d(cmd,real,k):
    A,Q=C.mat(cmd),C.mat(real); B=np.linalg.inv(C.mat(ref[max(0,k-9)]))[:3,:3]; return np.r_[B@(Q[:3,3]-A[:3,3])*1000,B@Rot.from_matrix(Q[:3,:3]@A[:3,:3].T).as_rotvec(degrees=True)]
def late(cmd,real,lo,hi):   # shift in controls at which the real wrist rotation matches the command best
    q=Rot.from_quat(cmd[:,3:]); p=Rot.from_quat(real[:,3:]); best=[]
    for n in range(0,13): best.append(np.degrees((q[lo-n:hi-n].inv()*p[lo:hi]).magnitude()).mean())
    i=int(np.argmin(best)); return i*20,round(best[i],1)
rr=[]
for r in R:
    run=Path(W+"flip/runs/"+r); c=np.load(run/"cmd.npy")[:700]; w=np.load(run/"wrist.npy"); w=w.reshape(len(w),-1)[:700]; j=np.load(run/"joints.npy")[:700]; rr.append((c,w,j))
print("robot wrist.npy",rr[0][1].shape, "first right",rr[0][1][350].round(3), "cmd",rr[0][0][350,7:14].round(3))
fs=sorted(glob.glob(WW+"code/artifacts/cube_new1/sim2sim/my_mj?_*/fc_46000__*/path.npy"))[::3]; ss=[]
for f in fs:
    p=np.load(f); h=np.load(os.path.dirname(f)+"/hands.npz")["hands"]
    if len(h)<700: continue
    n=len(p)-len(h); ss.append((p[n:][:700],h[:700]))
print("sim",len(ss),"path",np.load(fs[0]).shape,"right cmd",ss[0][0][350,8:15].round(3),"right real",ss[0][0][350,22:29].round(3))
print("REAL - COMMAND, block axes: mm x3, deg x3")
for k in range(345,391,5): print("%.1f"%(k/50),[d(c[k,7:14],w[k,-7:],k).round(0).astype(int).tolist() for c,w,j in rr],"|",np.median([d(p[k,8:15],p[k,22:29],k) for p,h in ss],0).round(0).astype(int).tolist())
for lo,hi in ((345,395),(100,160),(200,320),(100,690)): print("wrist rotation late by ms (rest deg), controls",lo,hi,"robot",[late(c[:,7:14],w[:,-7:],lo,hi) for c,w,j in rr],"| sim",[late(p[:,8:15],p[:,22:29],lo,hi) for p,h in ss[:12]])
print("index joints 24-27 reading - command, deg")
for k in range(365,391,5): print("%.1f"%(k/50),[np.degrees(j[k,38:42]-c[k,38:42]).round(0).astype(int).tolist() for c,w,j in rr],"|",np.median([np.degrees(h[k,64:68]-h[k,24:28]) for p,h in ss],0).round(0).astype(int).tolist())
tq=[np.degrees(np.load(os.path.dirname(f)+"/truth.npy")[380,24:28]) for f in fs if len(np.load(f))>=700]; print("true index angles at 7.6: robot",[(np.degrees(j[380,38:42])+ZI).round(0).astype(int).tolist() for c,w,j in rr],"sim 5/50/95",np.percentile(tq,(5,50,95),axis=0).round(0).astype(int).tolist())
