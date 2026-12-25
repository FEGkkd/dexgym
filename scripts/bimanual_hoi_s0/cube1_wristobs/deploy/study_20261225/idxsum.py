import os,sys; os.environ.setdefault("MUJOCO_GL","egl"); A=sys.argv[1:]; sys.argv=["x","none"]
import numpy as np
s=open("/DATA/dexgym/wristobs/tmp/m2/liftvid.py").read(); exec(s[:s.index('if __name__')])
sys.path.insert(0,W+"m3/a"); os.chdir(W+"m3/a"); import gap as GP; os.chdir(W+"m2")
from multiprocessing import Pool
rp=[p.format(BB="") for p in A]; BBB=WW+"code/artifacts/cube_new1/sim2sim/"; up=lambda Z,s:(Z[:3,:3]@[0,0,s*H[2]]+Z[:3,3])[2]*1000
face=lambda q:("under" if q[0]>23 and q[1]<20 else "edge" if q[0]>20 and q[1]>20 else "side" if q[1]>23 else "other")
def one(f):
    n=len(np.load(f)["cube"])
    if n<700: return f,n/50,None
    a,q,M,o=simu(f); h=[up(M[k],1)-up(RF[k],1) for k in range(385,430)]; X=np.linalg.inv(wr)@M[385]; g=GP.gaps(a[385],q[385],np.r_[X[:3,3],Rot.from_matrix(X[:3,:3]).as_quat()],o*1000); X=np.linalg.inv(RF[385])@M[385]
    return f,99,(max(h),face(g[1][6]),g[0][6],np.degrees(np.arccos(np.clip((np.trace(X[:3,:3])-1)/2,-1,1))))
if __name__=="__main__":
    for t in A:
        fs=sorted(glob.glob(BBB+t+"__*/hands.npz")); 
        with Pool(6) as P: r=P.map(one,fs)
        k=[x[2] for x in r if x[2]]; hh=np.array([x[0] for x in k]) if k else np.zeros(1)
        print(t.split("/")[-1],"runs",len(r),"finished",len(k),"| lost at",[round(x[1],1) for x in r if not x[2]],"| right end highest 7.7-8.6 s: median %.0f, max %.0f mm, >12 mm in %d"%(np.median(hh),hh.max(),(hh>12).sum()),"| index at 7.7 s",{q:sum(x[1]==q for x in k) for q in ("under","edge","side","other")},"touching",sum(x[2]<1.5 for x in k))
