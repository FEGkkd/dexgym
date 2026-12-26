"""fasum.py K...: new1_fa checkpoints against v42000 in the eight conditions (same robots, paired)"""
import numpy as np, sys, os; from scipy.stats import binomtest
C="/DATA/dexgym/wristobs/tmp/m2/c/"
def load(t):
    G={}
    for s in (51,52):
        if not os.path.exists(f"{C}{t}_{s}.npz"): continue
        z=np.load(f"{C}{t}_{s}.npz",allow_pickle=True); g=z["good"].reshape(len(z["names"]),-1).astype(bool)
        for i,n in enumerate(z["names"]): G.setdefault(str(n).split(" | ")[0],{})[s]=g[i]
    return G
A=load("fa_v42"); print("v42000", {c:"%d/%d"%(sum(x.sum() for x in v.values()),sum(len(x) for x in v.values())) for c,v in A.items()})
for k in sys.argv[1:]:
    B=load(k if "_" in k else "fa_"+k); a=b=np.zeros(0,bool); o=[]
    for c in B:
        S=[s for s in B[c] if s in A[c]]; x,y=(np.concatenate([G[c][s] for s in S]) for G in (A,B)); a,b=np.r_[a,x],np.r_[b,y]; o.append("%s %d (%+d)"%(c,y.sum(),int(y.sum())-int(x.sum())))
    p,q=int((a&~b).sum()),int((b&~a).sum()); print(k,"all %d, v42000 %d of %d, p %.4f |"%(b.sum(),a.sum(),len(a),binomtest(q,p+q).pvalue if p+q else 1),", ".join(o))
