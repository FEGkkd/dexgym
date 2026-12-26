# how hard every finger presses the block over the whole run: virtual depth (mm) = distance finger-block at the true angles minus the distance if the finger stood where its command puts it (block and arm fixed); robot fc46 (6 runs, recorded angles + zero) and simulation (true angles, true arm)
import sys,os,glob,json,numpy as np; sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/m3/a"); os.chdir("/DATA/dexgym/wristobs/tmp/m3/a")
import gap as GP; from gap import gaps,W; from multiprocessing import Pool; from pathlib import Path
src=open(W+'tmp/m2/phase46.py').read(); ns={}; exec(src[:src.index('def paths')],ns); C=ns['C']; g=ns['g']; IR=ns['IR']; sym=ns['sym']; Rot=ns['Rot']
cor=json.load(open(W+"tmp/flip/runs/pose_input.json"))["correction"]; Zr=np.radians(cor["zero_deg"]); off=np.array(cor["hands_mm"])
RR="20261225T131022 20261225T131221 20261225T131343 20261225T131457 20261225T131628 20261225T131755".split(); T=np.arange(50,700,int(os.environ.get("EVERY","10")))
q7=lambda M: np.r_[M[:3,3],Rot.from_matrix(M[:3,:3]).as_quat()]
def pair(arm,q,lead,c,o): a=gaps(arm,q,c,o)[0]; return np.stack((a,a-gaps(arm,q+lead,c,o)[0]))
def rob(r):
    run=Path(W+"tmp/flip/runs/"+r); t0=json.loads((run/"meta.json").read_text())["t0"]; P=np.load(run/"poses.npy"); P=P[P[:,0]!=0]; t=P[:,0]/1e9; st=(np.load(run/"stamps.npy")[:714,0]-t0)/1e9; J=np.load(run/"joints.npy"); U=np.load(run/"cmd.npy")[:714,14:54]
    x=[g.reference_camera@C.mat(p) for p in P[:,2:]]; s=min(sym,key=lambda s:C.angle((IR[0]@x[8]@s)[:3,:3]))
    return np.stack([pair(J[k,:14],J[k,14:]+Zr,U[k]-J[k,14:],q7(x[min(np.searchsorted(t,st[k]),len(x)-1)]@s),off) for k in T])
def simu(a):
    f,arm=a; D=os.path.dirname(f); z=np.load(f); h=z["hands"]; c=z["cube"]
    if len(c)<700: return None
    tr=np.load(D+"/truth.npy"); A=np.load(D+"/arms.npy"); k0=np.linspace(0,len(A)-1,len(c)+1).astype(int)[1:]; M=[C.mat(p) for p in c]; s=min(sym,key=lambda s:C.angle((IR[0]@M[5]@s)[:3,:3]))
    return np.stack([pair(A[k0[k],14:28],tr[k,:40],h[k,:40]-h[k,40:80],q7(M[k]@s),arm) for k in T])
if __name__=="__main__":
    X=sys.argv[1]; jobs=[]
    for F in sorted(glob.glob(W+"tmp/why/my_mjw_*.json")+glob.glob(W+"tmp/why/my_mjv_*.json")):
        for j in json.load(open(F)):
            f=W+"code/artifacts/cube_new1/sim2sim/"+os.path.basename(F)[:-5]+f"/{j['name']}/hands.npz"
            if j["name"].startswith(X+"__") and os.path.exists(f) and os.path.exists(os.path.dirname(f)+"/truth.npy"): jobs.append((f,j.get("arm_mm") or [[0,0,0]]*2))
    jobs=jobs[::max(1,len(jobs)//24)]
    with Pool(8) as p: R=p.map_async(rob,RR if X=="fc_46000" else []); S=[x for x in p.map(simu,jobs) if x is not None]; R=R.get()
    np.savez(W+f"tmp/m2/press_{X}.npz",robot=np.stack(R) if R else 0,sim=np.stack(S),T=T); print(X,"robot",len(R),"sim",len(S),"frames",len(T))
