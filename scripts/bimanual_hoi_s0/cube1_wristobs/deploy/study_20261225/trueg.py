# distances finger - block in the simulated runs with the TRUE finger angles and the TRUE place of the arms (gap46/gap15 used the encoder readings and the nominal arm base for the simulation: wrong by the hand's own zero error and arm shift)
import os,sys,json,glob; import numpy as np; from multiprocessing import Pool
os.chdir("/DATA/dexgym/wristobs/tmp/m3/a"); sys.path.insert(0,"."); import gap as GP; from pathlib import Path; from scipy.spatial.transform import Rotation as Rot
W="/DATA/dexgym/wristobs/"; B=W+"code/artifacts/cube_new1/sim2sim/"; X=sys.argv[1]; T=list(range(190,240,5))+list(range(345,431,5))
os.chdir(W+"tmp/m2"); src=open('phase46.py').read(); exec(src[:src.index('def paths')])
TOP="/DATA/dexgym/wristobs/"; BB=TOP+"code/artifacts/cube_new1/sim2sim/"; NAME=sys.argv[1]; T=list(range(190,240,5))+list(range(345,431,5))
def one(a):
    f,arm=a; D=os.path.dirname(f); tr=np.load(D+"/truth.npy"); A=np.load(D+"/arms.npy"); c=np.load(f)["cube"]
    if len(c)<435: return None
    k0=np.linspace(0,len(A)-1,len(c)+1).astype(int)[1:]; M=[C.mat(p) for p in c]; s=min(sym,key=lambda s:C.angle((IR[0]@M[5]@s)[:3,:3])); g=[];p=[]; ck=0
    for k in T:
        Y=M[k]@s; x=GP.gaps(A[k0[k],14:28],tr[k,:40],np.r_[Y[:3,3],Rot.from_matrix(Y[:3,:3]).as_quat()],arm); g.append(x[0]); p.append(x[1])
        w=GP.m.body('r_wrist').id; w=GP.d.xpos[w]+np.array(arm[1])/1000; ck=max(ck,1e3*np.linalg.norm((GP.wr@C.mat(tr[k,47:54]))[:3,3]-w))
    return np.array(g),np.array(p),ck
if __name__=="__main__":
    jobs=[]
    for e in ("mjw","mjv"):
        for F in glob.glob(TOP+f"tmp/why/my_{e}_*.json"):
            for j in json.load(open(F)):
                if not j["name"].startswith(NAME+"__"): continue
                f=BB+os.path.basename(F)[:-5]+f"/{j['name']}/hands.npz"
                if os.path.exists(f) and os.path.exists(os.path.dirname(f)+"/truth.npy"): jobs.append((f,j.get("arm_mm") or [[0,0,0]]*2))
    print(NAME,"runs with truth",len(jobs)); jobs=jobs[::2]
    with Pool(6) as P: r=[x for x in P.map(one,jobs) if x]
    g=np.stack([x[0] for x in r]); p=np.stack([x[1] for x in r]); print("check: wrist from joints + arm shift against the recorded true wrist, largest mm",round(max(x[2] for x in r),1)); np.savez(f"trueg_{NAME}.npz",g=g,p=p,T=T)
    n="Lth Lin Lmi Lri Lli Rth Rin Rmi Rri Rli".split(); face=lambda q:("under" if q[0]>23 and q[1]<20 else "edge" if q[0]>20 and q[1]>20 else "side" if q[1]>23 else "other")
    print("median mm (5-95 %) of right thumb, index, middle, ring, little")
    for i,k in enumerate(T): print("%.1f"%(k/50),["%s %.0f (%.0f..%.0f)"%(n[f],*np.percentile(g[:,i,f],(50,5,95))) for f in range(5,10)],"| index at",{q:round(float(np.mean([face(v)==q for v in p[:,i,6]])),2) for q in ("under","edge","side")})
