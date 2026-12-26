# points_compare.py [RUN_A RUN_B]: the version with the object's points (p256) against the one without (p0), checkpoint by checkpoint on the same 207 exam hands, policy and running average.
# kept | never more than 30 deg off | hands won and lost against the other version; then all checkpoints together, and where the fingers touch (edge_all.py: touching < 3 mm, way to the nearest edge).
# The checkpoints of one training are not independent: the pooled numbers show the direction, a decision needs the difference in most checkpoints.
import sys,os,glob,subprocess,numpy as np
W="/DATA/dexgym/wristobs/"; sys.path.insert(0,W+"tmp/m2"); RUNS=sys.argv[1:] or ["p256","p0"]; sys.argv=["x"]; src=open(W+"tmp/m2/track.py").read(); exec(src[:src.index("if __name__")])
W="/DATA/dexgym/wristobs/"; A=RUNS; EX=W+"code/artifacts/cube_new1/sim2sim/"; ITS=[33000+1000*k for k in range(1,6)]   # after track.py, which sets many short names
from multiprocessing import Pool
GROUPS=("main","slip","old","wide","slick","short")
def table(p,P):
    T={}
    for g in GROUPS:
        fs=sorted(glob.glob(EX+f"s7_{p}/{g}_{p}__*/hands.npz")); X=P.map(one,[(f,False) for f in fs])
        for f,x in zip(fs,X):
            if x is None: T[g,f.split("__")[-1].split("/")[0]]=(False,False); continue
            E=np.asarray(x[0]); o=np.arange(len(E))/50; T[g,f.split("__")[-1].split("/")[0]]=(True,bool(np.nanmax(E[(o>=2)&(o<14.5)])<30))
    return T
if __name__=="__main__":
    with Pool(8) as P:
        S={}
        for a in ("","a"):
            for it in ITS:
                for r in A:
                    n=f"{r}{a}_{it}"; t=table(n,P)
                    if len(t)==207: S[n]=t
        S["k10_33000"]=table("k10_33000",P); S["fc_46000"]=table("fc_46000",P)
    s=lambda t,c: sum(x[c] for x in t.values())
    for n in ("fc_46000","k10_33000"): print("%-12s kept %d within30 %d"%(n,s(S[n],0),s(S[n],1)))
    for a,label in (("","policy"),("a","running average")):
        tot=np.zeros((2,2)); both=0
        for it in ITS:
            x,y=(S.get(f"{r}{a}_{it}") for r in A); f=lambda t: "%3d/%3d"%(s(t,0),s(t,1)) if t else "   -   "; d=""
            if x and y:
                both+=1; tot+=[[s(x,0),s(x,1)],[s(y,0),s(y,1)]]
                d="kept +%d -%d  within30 +%d -%d"%tuple(sum(x[k][c]>y[k][c] if w else x[k][c]<y[k][c] for k in x) for c in (0,1) for w in (1,0))
            print("%-16s %d  %s %s  %s %s  %s"%(label,it,A[0],f(x),A[1],f(y),d))
        if both: print("%-16s mean of %d checkpoints: %s %.1f/%.1f  %s %.1f/%.1f"%(label,both,A[0],*(tot[0]/both),A[1],*(tot[1]/both)))
    names=[n for n in S if len(S[n])==207]; g=[f"sim:s7_{n}/*_{n}" for n in names]
    subprocess.run([sys.executable,"-W","ignore",W+"tmp/m2/edge_all.py","points",*g],cwd=W+"tmp/m2",stdout=subprocess.DEVNULL); z=np.load(W+"tmp/m2/edge_points.npz")
    print("touch: fingers within 3 mm at once | touches less than 4 mm from an edge | median way to the edge (kept runs)")
    for n,k in zip(names,g):
        if k+"|G" in z: G,E=z[k+"|G"],z[k+"|E"]; c=G<3; print("%-14s runs %3d  %.1f fingers  %2.0f%%  %.1f mm"%(n,len(G),c.sum()/np.isfinite(G).all(2).sum(),100*(E[c]<4).mean(),np.median(E[c])))
