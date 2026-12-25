# coverage.py: what does the robot do that the simulated runs of the same policy never do?  robot runs (fc46 6, k8 9, k6 4) against the exam hands of the same policy, per signal and part of the motion.
# prints signals whose robot median lies outside the middle 90 % of the simulated runs for at least two of the three policies with the same sign
import sys,json,glob,os,numpy as np; from pathlib import Path; from multiprocessing import Pool
BB="/DATA/dexgym/wristobs/"; N="Lth Lin Lmi Lri Lli Rth Rin Rmi Rri Rli".split(); WIN=((2,4.8),(4.8,8),(8,10),(10,11.4),(11.4,13.8)); GR=sys.argv[1] if len(sys.argv)>1 else "my_mjs_%s/%s"; SL=sys.argv[2] if len(sys.argv)>2 else "slip_sim.npz"
src=open(BB+"tmp/m2/phase46.py").read(); exec(src[:src.index("def paths")])
def feats(cmd,read,E,P):
    out={}; t=np.arange(len(cmd))/50; d=np.degrees(cmd-read); v=np.degrees(np.gradient(read,axis=0))*50; cv=np.degrees(np.gradient(cmd,axis=0))*50
    for a,b in WIN:
        w=(t>=a)&(t<b); k="%g-%g"%(a,b)
        for f in range(10):
            for j in range(4): out["load "+N[f]+str(j+1),k]=np.median(d[w,4*f+j]); out["held "+N[f]+str(j+1),k]=np.percentile(np.abs(d[w,4*f+j]),90)
            out["finger speed "+N[f],k]=np.sqrt((v[w,4*f:4*f+4]**2).mean()); out["command speed "+N[f],k]=np.sqrt((cv[w,4*f:4*f+4]**2).mean())
        out["block turn error",k]=np.nanmedian(E[w]); out["block place error",k]=np.nanmedian(P[w]); out["block turn error, worst",k]=np.nanmax(E[w])
    return out
def rb(r):
    R=Path(BB+"tmp/flip/runs/"+r); c,j=(np.load(R/n)[:714,14:].astype(float) for n in ("cmd.npy","joints.npy")); e=robot(r)[0]; E=np.linalg.norm(e[:,3:],axis=1); P=np.linalg.norm(e[:,:3],axis=1); return feats(c,j,np.resize(E,714) if len(E)>=714 else np.r_[E,np.full(714-len(E),np.nan)],np.r_[P,np.full(max(0,714-len(P)),np.nan)][:714])
def sm(f):
    try: z=np.load(f); h,c=z["hands"].astype(float),z["cube"]
    except Exception: return None
    if len(c)<714: return None
    M=[C.mat(p) for p in c[:714]]; s=min(sym,key=lambda s:C.angle((IR[0]@M[5]@s)[:3,:3])); D=np.stack([IR[min(max(0,k-9),len(IR)-1)]@M[k]@s for k in range(714)])
    return feats(h[:714,:40],h[:714,40:80],np.degrees(np.arccos(((np.trace(D[:,:3,:3],axis1=1,axis2=2)-1)/2).clip(-1,1))),1e3*np.linalg.norm(D[:,:3,3],axis=1))
def slipf(z,q):
    out={}; G,S,E,T=z[q+"|G"],z[q+"|S"],z[q+"|E"],z["T"]/50
    for a,b in WIN:
        w=(T>=a)&(T<b); k="%g-%g"%(a,b)
        for f in range(10):
            g=G[:,w,f]; s=S[:,w,f]; out["touching % "+N[f],k]=100*(g<3).mean(1); out["way off block mm "+N[f],k]=np.median(np.minimum(g,60),1)
            with np.errstate(all="ignore"): out["slides % "+N[f],k]=np.array([100*np.nanmean(np.where(np.isfinite(x),x>3,np.nan)) if np.isfinite(x).sum()>8 else np.nan for x in s])
        for nm,c in (("face",E[:,w]>=4),("edge",E[:,w]<4)): out["slides % on "+nm,k]=np.array([100*np.nanmean(np.where(np.isfinite(x)&y,x>3,np.nan)) for x,y in zip(S[:,w],c)])
        out["fingers touching",k]=(G[:,w]<3).sum(2).mean(1)
    return out
RUNS=dict(fc_46000="new1_fc:46000",k8_22000="new1_k8:22000",k6_20000="new1_k6:20000")
def runs(pol):
    a,b=RUNS[pol].split(":"); L=[]
    for m in sorted(Path(BB+"tmp/flip/runs").glob("2026*/meta.json")):
        try: p=json.loads(m.read_text())["policy"]; ok=isinstance(p,dict) and p["run"]==a and str(p["iteration"])==b and (np.load(m.parent/"stamps.npy")[:714,0]>0).sum()>700
        except Exception: ok=False
        if ok: L.append(m.parent.name)
    return L
if __name__=="__main__":
    zr,zs=np.load(BB+"tmp/m2/slip_rob.npz"),np.load(BB+"tmp/m2/"+SL); res={}
    with Pool(8) as p:
        for pol in RUNS:
            g=GR.replace("%s",pol); R=p.map(rb,runs(pol)); S=[x for x in p.map(sm,sorted(glob.glob(BB+"code/artifacts/cube_new1/sim2sim/"+g+"__*/hands.npz"))) if x is not None]; print(pol,"robot",len(R),"sim",len(S))
            if not S: continue
            A={k:(np.array([x[k] for x in R]),np.array([x[k] for x in S])) for k in R[0]}
            q=[x for x in zs.files if x.endswith(pol+"|G")]
            if q: a,b=slipf(zr,"rob:"+RUNS[pol]),slipf(zs,q[0][:-2]); A.update({k:(a[k],b[k]) for k in a})
            for k,(r,s) in A.items():
                m=np.nanmedian(r); lo,hi=np.nanpercentile(s,[5,95]); c=np.nanmedian(s); res.setdefault(k,{})[pol]=(m,c,lo,hi,0 if lo<=m<=hi else (1 if m>hi else -1),(m-c)/(.5*(hi-lo)+1e-6),float(np.mean((r>=np.nanmin(s))&(r<=np.nanmax(s)))))
    tot={}
    for (n,w),d in res.items(): c=n.split(" ")[0]+(" "+n.split(" ")[1] if n.startswith(("block","finger s","command")) else ""); t=tot.setdefault(c,[0,0,[]]); t[1]+=len(d); t[0]+=sum(x[4]!=0 for x in d.values()); t[2]+=[x[6] for x in d.values()]
    print("share of (policy, part) whose robot median is outside the simulated middle 90 %, and share of single robot runs inside the whole simulated range"); [print("  %-22s %3.0f %%   %3.0f %%"%(c,100*a/b,100*np.mean(i))) for c,(a,b,i) in tot.items()]
    L=[(max(abs(x[5]) for x in d.values()),n,w,d) for (n,w),d in res.items() if abs(sum(x[4] for x in d.values()))>=2]; print(len(L),"signals outside for at least two policies the same way: robot median (sim median, 5-95 %) for",list(RUNS))
    for q,n,w,d in sorted(L,key=lambda x:(x[1].split(" ")[0],x[1],float(x[2].split("-")[0]))): print("%-26s %-9s"%(n,w)," | ".join("%s%6.1f (%5.1f; %.1f..%.1f)"%("*" if x[4] else " ",x[0],x[1],x[2],x[3]) for x in d.values()))
