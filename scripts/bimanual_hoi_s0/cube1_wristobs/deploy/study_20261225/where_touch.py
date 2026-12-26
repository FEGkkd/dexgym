# where_touch.py OUT GROUP...: where on the block do the fingers touch?  GROUP = robot policy "rob:new1_k8:22000" or simulated "sim:my_mjw_k8_22000/k8_22000".
# per finger every 0.16 s: gap to the block (mm) and, at the nearest point on the block, the distance to the nearest edge of that face (mm; 0 = on the edge)
import sys,os; A=sys.argv[1:]; sys.argv=["x"]
exec(open("/DATA/dexgym/wristobs/tmp/m2/gapx.py").read().split("if __name__")[0])
H=np.array([24.975,24.975,49.935]); T=np.arange(100,692,8)
def edge(p):
    q=H-np.abs(p); q=np.clip(q,0,None); return np.sort(q,-1)[...,1]     # smallest = the touched face, second = way to its nearest edge
def rob2(r):
    run=Path(W+"tmp/flip/runs/"+r); t0=json.loads((run/"meta.json").read_text())["t0"]; P=np.load(run/"poses.npy"); P=P[P[:,0]!=0]; t=P[:,0]/1e9; S=np.load(run/"stamps.npy")[:714,0]; st=(S-t0)/1e9; J=np.load(run/"joints.npy"); n=int((S>0).sum())
    x=[g.reference_camera@C.mat(p) for p in P[:,2:]]; s=min(sym,key=lambda s:C.angle((IR[0]@x[8]@s)[:3,:3])); G=np.full((len(T),10),np.nan); E=G.copy()
    for i,k in enumerate(T):
        if k<n-1: a,b=gaps(J[k,:14],J[k,14:]+Zr,q7(x[min(np.searchsorted(t,st[k]),len(x)-1)]@s),off); G[i]=a; E[i]=edge(b)
    return G,E
def sim2(f):
    d=os.path.dirname(f); z=np.load(f); h=z["hands"]; c=z["cube"]
    if len(c)<700 or not os.path.exists(d+"/arms.npy"): return None
    a=np.load(d+"/arms.npy"); k0=np.linspace(0,len(a)-1,len(c)+1).astype(int)[1:]; M=[C.mat(p) for p in c]; s=min(sym,key=lambda s:C.angle((IR[0]@M[5]@s)[:3,:3])); X=[gaps(a[k0[k],14:28],h[k,40:80],q7(M[k]@s),np.zeros((2,3))) for k in T]; return np.stack([x[0] for x in X]),edge(np.stack([x[1] for x in X]))
if __name__=="__main__":
    out={}
    with Pool(8) as p:
        for q in A[1:]:
            k=q.split(":")
            if k[0]=="rob":
                L=[]
                for m_ in sorted(Path(W+"tmp/flip/runs").glob("2026*/meta.json")):
                    try: pol=json.loads(m_.read_text())["policy"]; ok=isinstance(pol,dict) and pol.get("run")==k[1] and str(pol.get("iteration"))==k[2] and (np.load(m_.parent/"stamps.npy")[:714,0]>0).sum()>700
                    except Exception: ok=False
                    if ok: L.append(m_.parent.name)
                X=p.map(rob2,L); print(q,len(L),L)
            else: X=[x for x in p.map(sim2,sorted(glob.glob(W+"code/artifacts/cube_new1/sim2sim/"+k[1]+"__*/hands.npz"))[::5]) if x is not None]; print(q,len(X))
            if X: out[q+"|G"]=np.stack([x[0] for x in X]); out[q+"|E"]=np.stack([x[1] for x in X])
    np.savez(W+"tmp/m2/edge_"+A[0]+".npz",T=T,**out)
