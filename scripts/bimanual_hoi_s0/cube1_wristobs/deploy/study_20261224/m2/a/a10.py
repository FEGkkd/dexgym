# which simulated robot fits the real one? ridge regression from behaviour (loads, commands, wrists, block, s39000 flying, 0.4-5.6 s) to the draws, learned on simulated robots, checked on held-out ones, then applied to the 12 real runs
import sys,numpy as np; sys.path.insert(0,"."); from a9 import *
OUT=sys.argv[1]; fs=sys.argv[2:]; W_=[(a,a+.8) for a in (.4,1.2,2.0,2.8,3.6,4.4)]; use=[i for i,n in enumerate(NAMES) if not (n.startswith("cmd") and n.endswith("1"))]
vec=lambda X: np.concatenate([win(X,a,b)[...,use] for a,b in W_],-1)
XS=np.concatenate([vec(simf(f,0)) for f in fs]); D=[np.load(f) for f in fs]; c=lambda k: np.concatenate([d[k].reshape(len(d[k]),-1) for d in D])
T=np.c_[c("zero"),c("strength"),c("friction"),c("hand_mm"),c("hand_deg"),c("pose_mm"),c("pose_deg")]; FN="Lthu Lind Lmid Lrin Llit Rthu Rind Rmid Rrin Rlit".split()
TN=[f"{k} {f}" for k in ("zero","strength","friction") for f in FN]+[f"hand mm {h}{x}" for h in "LR" for x in "xyz"]+[f"hand deg {h}{x}" for h in "LR" for x in "xyz"]+["pose mm "+x for x in "xyz"]+["pose deg "+x for x in "xyz"]
hm=c("hand_mm"); T=np.c_[T,hm[:,3:]-hm[:,:3]]; TN+=["rel hand mm "+x for x in "xyz"]
ok=np.isfinite(XS).all(1); XS,T=XS[ok],T[ok]; m,s=XS.mean(0),np.maximum(XS.std(0),.3); Z=np.clip((XS-m)/s,-3.5,3.5); mt,st=T.mean(0),T.std(0); Y=(T-mt)/st; n=len(Z); rng=np.random.default_rng(0); te=rng.permutation(n)[:n//5]; tr=np.setdiff1d(np.arange(n),te)
def fit(A,B,l): K=A@A.T+l*np.eye(len(A)); return A.T@np.linalg.solve(K,B)
best=max((300,1000,3000,10000),key=lambda l: -((Z[te]@fit(Z[tr],Y[tr],l)-Y[te])**2).mean()); P=Z[te]@fit(Z[tr],Y[tr],best); r2=1-((P-Y[te])**2).sum(0)/((Y[te]-Y[te].mean(0))**2).sum(0); B=fit(Z,Y,best)
ALL="130614 130909 175227 175429 175638 163822 164134 164342 164458 164723 172811 173151".split(); V=(np.array([vec(robf(r)) for r in ALL])-m)/s; VC=np.clip(V,-3.5,3.5); Q=VC@B*st+mt
print(n,"simulated robots, ridge",best,"; share of real features beyond 3.5 sd %.0f%% (simulated %.1f%%)"%(100*(np.abs(V)>3.5).mean(),100*(np.abs((XS-m)/s)>3.5).mean()))
print("draw: held-out R2 | estimate for the real robot, mean over 12 runs +- sd between runs (range drawn)")
import json; json.dump({n:float(Q[:,i].mean()) for i,n in enumerate(TN)},open(OUT,'w')); json.dump({n:[float(r2[i]),float(Q[:,i].std()),float(st[i]*max(1-r2[i],0)**.5)] for i,n in enumerate(TN)},open(OUT.replace('.json','_sd.json'),'w'))
print('world axes (reference -> world rotation)',np.round(Wm,2).tolist())
for i in np.argsort(-r2)[:40]: print("%-15s R2 %.2f | %+.2f +- %.2f  [%.2f %.2f] in units of the drawn sd %+.1f"%(TN[i],r2[i],Q[:,i].mean(),Q[:,i].std(),T[:,i].min(),T[:,i].max(),(Q[:,i].mean()-mt[i])/st[i]/max(r2[i],.05)**.5))

if __name__=="__main__":   # check on MuJoCo exam robots with known errors: estimate against truth
    import glob; S_=W+"code/artifacts/cube_new1/sim2sim/"; CA=json.load(open(W+"tmp/why/wy_00_x1_32.json")); D_=[]
    for g_ in ("wy_00_x1_32","ma_vel26_x1_48"):
        for q_ in json.load(open(W+("tmp/m2/a/" if g_[:2]=="ma" else "tmp/why/")+g_+".json")):
            f_=mjf(S_+g_+"/"+q_["name"]+"/",q_["correct"]) if q_["name"].startswith(("s39","h1")) else None
            if f_ is None or len(f_)<57: continue
            v_=vec(f_); 
            if not np.isfinite(v_).all(): continue
            a_=np.array(q_["arm_mm"])-np.array(q_["correct"]["hands_mm"]); b_=-(a_@Wm); z_=np.array(q_["zero"])-np.array(q_["correct"]["zero_deg"]); st_=np.array(q_["hkp"])[::4]
            t_={**{f"hand mm {h}{x}":b_[i,j] for i,h in enumerate("LR") for j,x in enumerate("xyz")},**{f"rel hand mm {x}":b_[1,j]-b_[0,j] for j,x in enumerate("xyz")},**{f"zero {f}":z_[4*i+np.array([0,2,3])].mean() for i,f in enumerate(FN)},**{f"strength {f}":st_[i] for i,f in enumerate(FN)}}; D_.append((v_,t_))
    V_=np.array([a for a,_ in D_]); Q_=np.clip((V_-m)/s,-3.5,3.5)@B*st+mt; print("\ncheck on",len(D_),"MuJoCo exam runs (features beyond 3.5 sd %.0f%%): truth mean | estimate mean | correlation over runs | robot estimate"%(100*(np.abs((V_-m)/s)>3.5).mean()))
    for k_ in list(D_[0][1]):
        t=np.array([x[k_] for _,x in D_]); i=TN.index(k_); print("%-15s %+.2f | %+.2f | r %.2f | robot %+.2f   (R2 %.2f)"%(k_,t.mean(),Q_[:,i].mean(),np.corrcoef(t,Q_[:,i])[0,1],Q[:,i].mean(),r2[i]))
