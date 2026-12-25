# shiftfit.py: is there one constant misplacement of each hand against the located block that explains why the same fingers sit too near / too far on the robot in every run?
# apparent gap (mm) of every finger every 0.08 s with the contact normal; robot minus median of the simulated exam runs of the same policy; fitted as a shift + small turn of the hand, constant in the hand frame or in the lab frame.
import sys; sys.argv=["x"]; exec(open("/DATA/dexgym/wristobs/tmp/m2/slip.py").read().split('if __name__=="__main__"')[0])
T=np.arange(100,692,4); BW=[mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,x) for x in ("l_palm_link","r_palm_link")]
if min(BW)<0:
    par=lambda g:m.geom_bodyid[g]
    def root(g):
        b=par(g)
        while "finger" in (mj.mj_id2name(m,mj.mjtObj.mjOBJ_BODY,b) or ""): b=m.body_parentid[b]
        return b
    BW=[root(F[0][0]),root(F[5][0])]
def rows(arms,hands,P,off):
    G=np.full((len(T),10),np.nan); Nn=np.full((len(T),10,3),np.nan); Pp=Nn.copy(); Rh=np.full((len(T),2,3,3),np.nan); Xh=np.full((len(T),2,3),np.nan)
    for i,k in enumerate(T):
        if k>=len(P): break
        X=frame(arms[k],hands[k],P[k],off)
        for s in (0,1): Rh[i,s]=d.xmat[BW[s]].reshape(3,3); Xh[i,s]=d.xpos[BW[s]]
        for f,g_ in enumerate(F):
            best=9.
            for g in g_:
                for h in cg:
                    ft=np.zeros(6); x=mj.mj_geomDistance(m,d,g,h,.05,ft)
                    if x<best: best=x; v=ft.copy()
            q=v[3:]-v[:3]; q=q/(np.linalg.norm(q)+1e-12)*(1 if best>0 else -1); G[i,f]=best*1000; Nn[i,f]=q; Pp[i,f]=v[:3]
    return G,Nn,Pp,Rh,Xh
run=rows
def simr2(f): return simr(f)
if __name__=="__main__":
    import json as js; POL=dict(fc_46000="new1_fc:46000",k8_22000="new1_k8:22000",k6_20000="new1_k6:20000",v_42000="new1_v:42000"); out={}
    with Pool(10) as p:
        for q,s in POL.items():
            a,b=s.split(":"); L=[]
            for m_ in sorted(Path(W+"tmp/flip/runs").glob("2026*/meta.json")):
                try: z=js.loads(m_.read_text())["policy"]; ok=isinstance(z,dict) and z.get("run")==a and str(z.get("iteration"))==b and (np.load(m_.parent/"stamps.npy")[:714,0]>0).sum()>700
                except Exception: ok=False
                if ok: L.append(m_.parent.name)
            R=[x for x in p.map(robr,L)]; S=[x for x in p.map(simr,sorted(glob.glob(W+"code/artifacts/cube_new1/sim2sim/my_mjs_*/%s__*/hands.npz"%q))[::4]) if x is not None]; print(q,len(R),len(S),flush=True)
            if not S: continue
            for n,i in zip(("G","N","P","R","X"),range(5)): out[q+"|rob"+n]=np.stack([x[i] for x in R]); out[q+"|sim"+n]=np.stack([x[i] for x in S])
            out[q+"|runs"]=np.array(L)
    np.savez(W+"tmp/m2/shift.npz",T=T,**out)
