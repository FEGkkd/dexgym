# a13.py GROUP...: per variant of MuJoCo groups: outcome of s39000 / joined / x41000 and distance to the 12 real runs before they part (0.4-5.6 s all, 5.8-8.2 s s39000 against the five s39000 runs, h1 against its seven); distance = mean |real mean - simulated mean| in sd of the plain exam
import sys; sys.path.insert(0,"."); from a12 import *; from collections import defaultdict; import os; sys.path.insert(0,W+"tmp/why"); from whysum import one
ALL="130614 130909 175227 175429 175638 163822 164134 164342 164458 164723 172811 173151".split(); use=np.array([i for i,n in enumerate(NAMES) if not (n.startswith("cmd") and n.endswith("1"))])
E_=[(a,a+.65) for a in np.arange(.4,5.1,.65)]; L_=[(a,a+.6) for a in (5.8,6.4,7.0,7.6)]
def fm(X,w): import warnings; warnings.simplefilter("ignore"); return np.array([win(X,a,b)[...,use] for a,b in w])   # windows x runs x features
c_=W+"tmp/m2/a/base13.npz"
if not os.path.exists(c_):
    b=group(["e_new1_s_39000_x1_32","e_new1_h1_41000_x1_32"],0); s=group(["e_new1_s_39000_x1_32"],0); h=group(["e_new1_h1_41000_x1_32"],0); R_={r:robf(r) for r in ALL}; P=lambda rs: np.array([np.r_[R_[r],np.full((142-len(R_[r]),R_[r].shape[1]),np.nan)] for r in rs])
    np.savez(c_,sE=np.nanstd(fm(b,E_),1),sL=np.nanstd(np.concatenate([fm(s,L_),fm(h,L_)],1),1),rE=np.nanmean(fm(P(ALL),E_),1),rS=np.nanmean(fm(P(ALL[:5]),L_),1),rH=np.nanmean(fm(P(ALL[5:]),L_),1))
Q=np.load(c_); sE,sL=np.maximum(Q["sE"],.5),np.maximum(Q["sL"],.5)
V=defaultdict(list)
for g_ in sys.argv[1:]:
    for d in sorted(glob.glob(S_+g_+"/*/")):
        if not os.path.exists(d+"hands.npz"): continue
        n=d.split("/")[-2]; v=n.split("__")[0] if "__" in n else g_; f=mjf(d,K_); f=np.r_[f,np.full((142-len(f),f.shape[1]),np.nan)]; V[v].append((f,one(np.load(d+"hands.npz"))))
print("%-30s %9s | lost <4.5 -5.8 -9.5 -12.5 later or off | dist early | dist 5.8-8.2 | err z at 10.6 11.2 12"%("variant","success"))
for v,L in V.items():
    X=np.array([x for x,_ in L]); o=[y for _,y in L]; n=np.array([y["n"] for y in o]); ok=np.array([y["ok"] for y in o]); dE=np.nanmean(np.abs(np.nanmean(fm(X,E_),1)-Q["rE"])/sE); R0=Q["rS"] if v.startswith("s39") or "s_39000" in v else Q["rH"]; dL=np.nanmean(np.abs(np.nanmean(fm(X,L_),1)-R0)/sL) if len(X) else np.nan
    z=np.abs(X[:,:,-1]); print("%-30s %3d /%3d | %2d %2d %2d %2d %2d | %.2f | %.2f |"%(v,ok.sum(),len(ok),(n<225).sum(),((n>=225)&(n<290)).sum(),((n>=290)&(n<475)).sum(),((n>=475)&(n<625)).sum(),((n>=625)&~ok).sum(),dE,dL)," ".join("%.0f"%np.nanmedian(z[:,t]) for t in (106,112,120)))
