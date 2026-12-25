# slip.py OUT GROUP...: how far do touching fingers slide on the block?  GROUP as in where_touch.py ("rob:RUN:ITER" | "sim:GROUPDIR/POLICY").
# every 0.04 s and finger: the two material points that touch now (gap < 3 mm) are followed for 0.1 s; slip = how far they have moved apart along the surface (mm; rolling counts as ~0).
# 2026-12-25 20:14: the simulated readings now get the same installed zero and hand correction as the robot (before, only the robot had them: contact shares of the two could not be compared).
# block poses of robot and simulation get the same smoothing; the simulated ones first get the robot's measuring noise (taken from the robot runs themselves).
import sys,os; A=sys.argv[1:]; sys.argv=["x"]
exec(open("/DATA/dexgym/wristobs/tmp/m2/gapx.py").read().split("if __name__")[0])
import mujoco as mj; from scipy.signal import savgol_filter as sg
m,d,adr,cq,wr,F,cg=GP.m,GP.d,GP.adr,GP.cq,GP.wr,GP.F,GP.cg; H=np.array([24.975,24.975,49.935]); T=np.arange(100,692,2); L_=5
def smooth(P):   # list of 4x4 -> smoothed 4x4 (N)
    p=np.stack([M[:3,3] for M in P]); q=np.stack([Rot.from_matrix(M[:3,:3]).as_quat() for M in P])
    for i in range(1,len(q)): q[i]*=np.sign((q[i]*q[i-1]).sum()) or 1
    ps,qs=sg(p,9,2,axis=0),sg(q,9,2,axis=0); qs/=np.linalg.norm(qs,axis=1)[:,None]; O=np.tile(np.eye(4),(len(P),1,1)); O[:,:3,3]=ps; O[:,:3,:3]=Rot.from_quat(qs).as_matrix(); return O,np.std(p-ps,0).mean()*1000,np.degrees((Rot.from_quat(qs).inv()*Rot.from_quat(q)).magnitude()).mean()
def frame(arm,fing,M,off):
    d.qpos[adr]=np.r_[arm,fing]; X=wr@M; d.qpos[cq:cq+3]=X[:3,3]; z=np.zeros(4); mj.mju_mat2Quat(z,X[:3,:3].ravel()); d.qpos[cq+3:cq+7]=z; mj.mj_kinematics(m,d)
    for i,G in enumerate(F): d.geom_xpos[G]+=np.array(off[i//5])/1000
    return X
def run(arms,hands,P,off):
    N=len(P); G=np.full((len(T),10),np.nan); S=G.copy(); E=G.copy()
    for i,k in enumerate(T):
        if k+L_>=N: break
        X=frame(arms[k],hands[k],P[k],off); keep=[]
        for f,g_ in enumerate(F):
            best=9.; v=None
            for g in g_:
                for h in cg:
                    ft=np.zeros(6); x=mj.mj_geomDistance(m,d,g,h,.03,ft)
                    if x<best: best=x; v=(g,ft.copy())
            G[i,f]=best*1000
            if best<.003:
                g,ft=v; b=X[:3,:3].T@(ft[3:]-X[:3,3]); q=np.clip(H-np.abs(b*1000),0,None); E[i,f]=np.sort(q)[1]; n=ft[3:]-ft[:3]; n=X[:3,:3].T@n; n/=np.linalg.norm(n)+1e-12
                keep.append((f,g,d.geom_xmat[g].reshape(3,3).T@(ft[:3]-d.geom_xpos[g]),b,n))
        X=frame(arms[k+L_],hands[k+L_],P[k+L_],off)
        for f,g,a,b,n in keep:
            w=X[:3,:3].T@(d.geom_xpos[g]+d.geom_xmat[g].reshape(3,3)@a-X[:3,3])-b; a0=None; S[i,f]=np.linalg.norm(w-n*(w@n))*1000
    return G,S,E
def robr(r):
    R=Path(W+"tmp/flip/runs/"+r); t0=json.loads((R/"meta.json").read_text())["t0"]; P=np.load(R/"poses.npy"); P=P[P[:,0]!=0]; t=P[:,0]/1e9; S=np.load(R/"stamps.npy")[:714,0]; st=(S-t0)/1e9; J=np.load(R/"joints.npy"); n=int((S>0).sum())
    x=[g.reference_camera@C.mat(p) for p in P[:,2:]]; s=min(sym,key=lambda s:C.angle((IR[0]@x[8]@s)[:3,:3])); O,a,b=smooth([M@s for M in x]); return run(J[:,:14],J[:,14:]+Zr,[O[min(np.searchsorted(t,st[k]),len(O)-1)] for k in range(n)],off)+((a,b),)
def simr(f):
    D=os.path.dirname(f); z=np.load(f); h=z["hands"]; c=z["cube"]
    if len(c)<700 or not os.path.exists(D+"/arms.npy"): return None
    a=np.load(D+"/arms.npy"); k0=np.linspace(0,len(a)-1,len(c)+1).astype(int)[1:]; M=[C.mat(p) for p in c]; s=min(sym,key=lambda s:C.angle((IR[0]@M[5]@s)[:3,:3])); r=np.random.default_rng(0); Q=[]
    for X in M: X=(X@s).copy(); X[:3,3]+=r.normal(0,NO[0]/1000,3); X[:3,:3]=X[:3,:3]@Rot.from_rotvec(np.radians(r.normal(0,NO[1]/1.6,3))).as_matrix(); Q.append(X)
    O,x,y=smooth(Q); return run(a[k0,14:28],h[:,40:80]+Zr,O,off)+((x,y),)
NO=[float(x) for x in os.environ.get("NOISE","0.5,0.5").split(",")]
if __name__=="__main__":
    out={}
    with Pool(int(os.environ.get("J","8"))) as p:
        for q in A[1:]:
            k=q.split(":")
            if k[0]=="rob":
                L=[]
                for m_ in sorted(Path(W+"tmp/flip/runs").glob("2026*/meta.json")):
                    try: pol=json.loads(m_.read_text())["policy"]; ok=isinstance(pol,dict) and pol.get("run")==k[1] and str(pol.get("iteration"))==k[2] and (np.load(m_.parent/"stamps.npy")[:714,0]>0).sum()>700
                    except Exception: ok=False
                    if ok: L.append(m_.parent.name)
                X=p.map(robr,L)
            else: X=[x for x in p.map(simr,sorted(glob.glob(W+"code/artifacts/cube_new1/sim2sim/"+k[1]+"__*/hands.npz"))[::int(os.environ.get("EVERY","6"))]) if x is not None]
            if not X: print(q,"none"); continue
            print(q,len(X),"noise mm/deg",np.round(np.mean([x[3] for x in X],0),2)); G,S,E=(np.stack([x[i] for x in X]) for i in range(3))
            for n,z in zip("GSE",(G,S,E)): out[q+"|"+n]=z
            t=T/50; line=[]
            for a,b in ((2,4.8),(4.8,8),(8,10),(10,11.4),(11.4,13.8),(2,13.8)):
                w=(t>=a)&(t<b); s=S[:,w]; e=E[:,w]; c=np.isfinite(s); v=s[c]; line.append("%g-%gs med %.1f >3mm %2.0f%% >6mm %2.0f%% (edge %2.0f/face %2.0f)"%(a,b,np.median(v),100*(v>3).mean(),100*(v>6).mean(),100*(s[c&(e<4)]>3).mean(),100*(s[c&(e>=4)]>3).mean()))
            print("   "+" | ".join(line)); print("   per finger >3mm %:"," ".join("%s %.0f"%(n,100*(S[:,:,i][np.isfinite(S[:,:,i])]>3).mean()) for i,n in enumerate("Lth Lin Lmi Lri Lli Rth Rin Rmi Rri Rli".split())),flush=True)
    np.savez(W+"tmp/m2/slip_"+A[0]+".npz",T=T,**out)
