# bar3.py NAME... [REF=fc_46000] [TAG=s6]: may a policy go to the robot?  The rule chris agreed to on 2026-12-26 01:28 (in place of "no group below", which was mine):
# 1 both totals, block kept and never more than 30 deg off after 2 s, above the reference; 2 every group hand by hand against the reference on the same hands: worse only if the one-sided sign test gives p < 0.05, the main group only on "within 30 deg" (its hands were chosen as ones that 46000 keeps);
# 3 the ONE chosen checkpoint and the reference take the set once more with new noise (other seeds) and must pass 1 and 2 again; at most two checkpoints of one training are sent there.  This script does 1 and 2 on whatever set TAG names.
import sys,glob,os,numpy as np; from math import comb
W="/DATA/dexgym/wristobs/"; GROUPS=("main","slip","old","wide","slick","short")
def worse(l,w): n=l+w; return n>0 and sum(comb(n,i) for i in range(l,n+1))/2**n<.05
def verdict(new,old):   # {(group, hand): (kept, clean)} of both, same keys -> (passes, text)
    assert set(new)==set(old),"not the same hands"; K=sorted(old); tot=[[sum(t[k][c] for k in K) for c in (0,1)] for t in (new,old)]; bad=[]; out=[]
    for c,n in ((0,"kept"),(1,"within 30")):
        if tot[0][c]<=tot[1][c]: bad.append("total %s %d, needs more than %d"%(n,tot[0][c],tot[1][c]))
    for g in GROUPS:
        for c,n in ((0,"kept"),(1,"within 30")):
            k=[x for x in K if x[0]==g]; l=sum(old[x][c] and not new[x][c] for x in k); w=sum(new[x][c] and not old[x][c] for x in k)
            out.append("%s %s -%d +%d"%(g,n,l,w))
            if worse(l,w) and not (g=="main" and c==0): bad.append("%s %s: %d hands lost, %d won"%(g,n,l,w))
    return not bad,"kept %d within 30 %d of %d | "%(*tot[0],len(K))+("PASSES 1 and 2" if not bad else "no: "+"; ".join(bad)),out
if __name__=="__main__":
    src=open(W+"tmp/m2/track.py").read(); exec(src[:src.index("if __name__")])   # it sets many short names, so mine come after it
    W="/DATA/dexgym/wristobs/"; opt=dict(a.split("=") for a in sys.argv[1:] if "=" in a); names=[a for a in sys.argv[1:] if "=" not in a]; ref=opt.get("REF","fc_46000"); tag=opt.get("TAG","s6"); EX=W+"code/artifacts/cube_new1/sim2sim/"
    def table(p,P):
        T={}
        for g in GROUPS:
            fs=sorted(glob.glob(EX+f"{tag}_{p}/{g}_{p}__*/hands.npz")); X=P.map(one,[(f,False) for f in fs])
            for f,x in zip(fs,X):
                if x is None: T[g,f.split("__")[-1].split("/")[0]]=(False,False); continue
                E=np.asarray(x[0]); o=np.arange(len(E))/50; T[g,f.split("__")[-1].split("/")[0]]=(True,bool(np.nanmax(E[(o>=2)&(o<14.5)])<30))
        return T
    with Pool(8) as pool:
        old=table(ref,pool); assert old,"no exam of "+ref; print("%-12s kept %d within 30 %d of %d"%(ref,sum(x[0] for x in old.values()),sum(x[1] for x in old.values()),len(old)))
        for p in names: a,t,o=verdict(table(p,pool),old); print("%-12s %s"%(p,t)); print("             "+", ".join(o)) if "V" in opt else None
