import numpy as np
from scipy.spatial.transform import Rotation as R
W="/DATA/dexgym/wristobs/"; F=W+"tmp/flip/runs/"
def hf(x): d=x[2:]-2*x[1:-1]+x[:-2]; return np.median(np.abs(d),0)/.6745/np.sqrt(6)
def rv(q): r=R.from_quat(q); return np.degrees((r[2:]*r[1:-1].inv()).as_rotvec()-(r[1:-1]*r[:-2].inv()).as_rotvec())
for r in "20261225T131022 20261225T131457 20261225T190302 20261225T190409".split():
    j=np.load(F+r+"/joints.npy")[::3,-40:]; c=np.load(F+r+"/cmd.npy")[::3,-40:]; q=np.load(F+r+"/qd.npy")[::3]; w=np.load(F+r+"/wrist.npy")[::3]; p=np.load(F+r+"/poses.npy"); s=slice(35,230)
    print(r,"50 Hz: reading noise %.3f deg, speed noise %.3f rad/s, command jitter %.3f deg (max joint %.3f)"%(np.median(np.degrees(hf(j[s]))),np.median(hf(q[s])),np.median(np.degrees(hf(c[s]))),np.degrees(hf(c[s])).max()),"wrist",w.shape,"poses",p.shape,end=" ")
    x=w.reshape(len(w),2,-1); print("wrist mm",np.round(1e3*hf(x[s][...,:3].reshape(-1,6)),3) if x.shape[-1]>=7 else x.shape)
    try:
        P=p.reshape(len(p),-1); i=np.r_[True,np.abs(np.diff(P[:,:3],axis=0)).sum(1)>0]; P=P[i]; print("   block frames",len(P),"noise mm",np.round(1e3*hf(P[60:300,:3]),2), "cols",P.shape[1])
        for a in (3,):
            Q=P[60:300,a:a+4]; print("   deg",np.round(np.median(np.abs(rv(Q)),0)/.6745/np.sqrt(6),2))
    except Exception as e: print("   ",e)
