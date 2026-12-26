# most likely robot: logistic surrogates of the outcomes over the wide draws, joint likelihood of all robot facts, Gaussian prior = measured uncertainty; writes specs around the optimum
import sys,json; sys.path.insert(0,"."); from a7 import *
fs=sys.argv[1:]; PR=float(__import__("os").environ.get("PRIOR",1)); TAG=__import__("os").environ.get("TAG","m1")
Zs=[np.load(f) for f in fs]; c=lambda k: np.concatenate([z[k].reshape(len(z[k]),-1) for z in Zs]); G=np.concatenate([z["good"] for z in Zs],1); A=np.concatenate([z["at"] for z in Zs],1); E=[np.concatenate([z["z"][p][:,:119,0].astype(float) for z in Zs]) for p in (0,1,2)]
cols=[("zero",10,0,1.5),("strength",10,.8,.17),("friction",10,.4,.06),("hand_mm",6,0,1.7),("hand_deg",6,0,.5),("pose_mm",3,0,1.),("pose_deg",3,0,.9)]
X=np.concatenate([(c(k)-m)/s for k,n,m,s in cols],1); FN="Lthu Lind Lmid Lrin Llit Rthu Rind Rmid Rrin Rlit".split(); nm=[f"{k}:{i}" for k,n,_,_ in cols for i in range(n)]
nice=[f"{k} {FN[i]}" if n==10 else f"{k} {(['Lx','Ly','Lz','Rx','Ry','Rz'] if n==6 else ['x','y','z'])[i]}" for k,n,_,_ in cols for i in range(n)]
at=A; L=lambda i,a,b: (~G[i])&(at[i]>=a)&(at[i]<b); late=lambda i: (~G[i])&((at[i]>=9.5)|(at[i]<0)); f39=L(0,0,5.8); m39=L(0,5.8,9.5); lag=(np.nanmax(E[0][:,54:61],1)>35)
al=~f39; al9=al&~m39; x1=L(2,0,5.8)|((np.nanmax(E[2][:,20:58],1)>50)); h=(~G[1])&(at[1]>=5.8)|(~G[1])&(at[1]<0)
F=[("s39 lost in the first turn",f39,np.ones(len(X),bool),0,12),("s39 lost 5.8-9.5",m39,al,0,5),("s39 lost after 9.5",late(0),al9,4,4),("h1 lost after 5.8",h,al,0,7),("x41 lost or > 50 deg off in the first turn",x1,np.ones(len(X),bool),2,2),("s39 behind > 35 deg at 5.5-6.1",lag&al,al,7,12)]
def fit(X,y,l2=3.):
    X=np.c_[X,np.ones(len(X))]; w=np.zeros(X.shape[1]); D=np.r_[np.full(X.shape[1]-1,l2),0]
    for _ in range(40): p=1/(1+np.exp(-X@w)); H=(X.T*(p*(1-p)+1e-6))@X+np.diag(D+1e-9); w=w-np.linalg.solve(H,X.T@(p-y)+D*w)
    return w
Ws=[fit(X[s],y[s].astype(float)) for _,y,s,_,_ in F]; rng=np.random.default_rng(1); idx=rng.permutation(len(X)); te=idx[:len(X)//4]; tr=idx[len(X)//4:]
def auc(p,y): o=np.argsort(p); r=np.empty(len(p)); r[o]=np.arange(len(p)); return (r[y].mean()-(y.sum()-1)/2)/(~y).sum()
print("robots",len(X)); 
for (n,y,s,a,b),w in zip(F,Ws): t_=te[s[te]]; r_=tr[s[tr]]; v=fit(X[r_],y[r_].astype(float)); print("  %-45s sim %4.1f%%  robot %d/%d  held-out AUC %.2f"%(n,100*y[s].mean(),a,b,auc(X[t_]@v[:-1],y[t_])))
import torch
W_=torch.tensor(np.array(Ws)); k_=torch.tensor([float(a) for *_,a,b in F]); n_=torch.tensor([float(b) for *_,a,b in F]); d=torch.zeros(X.shape[1],dtype=torch.double,requires_grad=True); o=torch.optim.LBFGS([d],max_iter=300)
def loss(): lg=W_[:,:-1]@d+W_[:,-1]; return -(k_*torch.nn.functional.logsigmoid(lg)+(n_-k_)*torch.nn.functional.logsigmoid(-lg)).sum()+PR*.5*(d**2).sum()
def cl(): o.zero_grad(); l=loss(); l.backward(); return l
o.step(cl); q=d.detach().numpy(); print("optimum: distance from the measured values %.1f sd in %d dimensions; predicted:"%(np.linalg.norm(q),len(q)),"; ".join("%s %.0f%%"%(n,100/(1+np.exp(-(w[:-1]@q+w[-1])))) for (n,*_),w in zip(F,Ws)))
oo=np.argsort(-abs(q))[:16]; ms={f"{k}:{i}":(m,s) for k,n,m,s in cols for i in range(n)}; print("  "," | ".join("%s %+.2f"%(nice[i],ms[nm[i]][0]*(cols[[c_[0] for c_ in cols].index(nm[i].split(':')[0])][0] in("strength","friction"))+ms[nm[i]][1]*q[i]) for i in oo))
sp=dict(zero=[-.7,.7],zero_joint=[-.7,.7],strength=[.72,.88],friction=[.37,.43],jfriction=[.2,1.],hand_mm=[-.8,.8],hand_deg=[-.25,.25],pose_mm=[-.5,.5],pose_deg=[-.5,.5],com_mm=[0,0],mass=[.95,1.05],edges=[-1.65,-.05],add={nm[i]:round(float(q[i]*ms[nm[i]][1]),3) for i in range(len(q))}); json.dump(sp,open(f"g/{TAG}.json","w"))
