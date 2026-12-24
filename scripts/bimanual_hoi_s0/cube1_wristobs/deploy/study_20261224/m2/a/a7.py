# which draws make s39000 lose after 9.5 s while the joined policy finishes (paired robots), and which make x41000 lose the first turn
import sys,numpy as np,torch
def logit(X,y,l2=10.):   # ridge logistic regression, Newton
    X=np.c_[X,np.ones(len(X))]; w=np.zeros(X.shape[1]); D=np.r_[np.full(X.shape[1]-1,l2),0]
    for _ in range(30): p=1/(1+np.exp(-X@w)); g=X.T@(p-y)+D*w; H=(X.T*(p*(1-p)+1e-6))@X+np.diag(D+1e-9); w=w-np.linalg.solve(H,g)
    return w[:-1]
F="Lthu Lind Lmid Lrin Llit Rthu Rind Rmid Rrin Rlit".split(); XYZ="xyz"
def load(fs):
    Z=[np.load(f) for f in fs]; c=lambda k: np.concatenate([z[k] for z in Z],1 if k in("good","at") else 0)
    G=c("good"); A=c("at"); N={}
    for k in("friction","strength","zero"): v=c(k); N.update({f"{k} {F[i]}":v[:,i] for i in range(10)})
    h=c("hand_mm"); N.update({f"hand mm {'LR'[a]}{XYZ[b]}":h[:,a,b] for a in(0,1) for b in range(3)}); N.update({f"rel hand mm {XYZ[b]}":h[:,0,b]-h[:,1,b] for b in range(3)})
    h=c("hand_deg"); N.update({f"hand deg {'LR'[a]}{XYZ[b]}":h[:,a,b] for a in(0,1) for b in range(3)})
    for k in("pose_mm","pose_deg"): v=c(k); N.update({f"{k} {XYZ[i]}":v[:,i] for i in range(3)})
    zj=c("zero_joint"); N.update({f"zj {F[j//4]}{j%4}":zj[:,j] for j in range(40)}); jf=c("jfriction"); N.update({f"jfric {F[i]}":jf[:,4*i:4*i+4].mean(1) for i in range(10)}); e=c("edges"); N["edge short"]=e[:,0]; N["mass"]=c("mass")[:,0]
    return G,A,N
def out(G,A): late=(~G)&((A>=9.5)|(A<0)); early=(~G)&(A>0)&(A<5.8); return late,early
if __name__=="__main__":
    G,A,N=load(sys.argv[1:]); late,early=out(G,A); ok58=~early[0]; print("paired: s39 late loss & h1 ok",(late[0]&G[1]).sum(),"| h1 late loss & s39 ok",(late[1]&G[0]).sum(),"| both ok",(G[0]&G[1]).sum(),"| x41 first turn lost & s39 past it",(early[2]&~early[0]).sum(),"| all three facts",(late[0]&G[1]&early[2]).sum())
    K=[k for k in N if not k.startswith("rel")]; X=np.array([N[k] for k in K]).T; Xs=(X-X.mean(0))/X.std(0)
    for lab,y,s in (("s39 loses late, h1 finishes (among those one of them finishes)",late[0]&G[1],(G[0]|G[1])&~early[0]),("h1 loses late",late[1],~early[1]&~((A[1]>=5.8)&(A[1]<9.5))),("x41 loses first turn",early[2],np.ones(len(X),bool)),("s39 loses first turn",early[0],np.ones(len(X),bool)),("s39 loses 5.8-9.5",(A[0]>=5.8)&(A[0]<9.5),~early[0])):
        w=logit(Xs[s],y[s].astype(float)); o=np.argsort(-abs(w))[:14]
        print("\n%s: %d of %d"%(lab,y[s].sum(),s.sum())); print("   "," | ".join("%s %+.2f (%.0f->%.0f%%)"%(K[i],w[i],100*y[s][X[s][:,i]<np.percentile(X[s][:,i],25)].mean(),100*y[s][X[s][:,i]>np.percentile(X[s][:,i],75)].mean()) for i in o))
