# simulated robots whose s39000 run goes wrong the way the real ones did (block error and position 9.3-11.9 s): how many, do they finish with the joined policy, which draws
import sys; sys.path.insert(0,"."); from a9 import *; from a7 import load,out,logit
fs=sys.argv[1:]; ib=[NAMES.index("block "+x) for x in ("x","y","z","rx","ry","rz")]; SC=np.array([5,5,5,6,6,6.]); w=slice(93,119)
pad=lambda x: np.r_[x[:142],np.full((max(0,142-len(x)),x.shape[1]),np.nan)]
RF=np.array([pad(robf(r))[:,ib] for r in ("130614","130909","175227","175429")]); RO=np.array([pad(robf(r))[:,ib] for r in "163822 164134 164342 164458 164723 172811 173151".split()])
print("real runs, mean of block x y z mm rx ry rz deg at 9.6 10.1 10.5 10.9 11.3 11.7 s"); 
for l,Q in (("s39000",RF),("joined",RO)): print("  ",l," | ".join(" ".join("%+.0f"%v for v in np.nanmean(Q[:,t],0)) for t in (95,100,104,108,112,116)))
D=[];G=[];A=[];XB=[]
for f in fs:
    g_,a_,_=load([f]); G.append(g_); A.append(a_); XB.append([simf(f,p)[:,:119,ib] for p in (0,1)])
G=np.concatenate(G,1); A=np.concatenate(A,1); X0=np.concatenate([x[0] for x in XB]); X1=np.concatenate([x[1] for x in XB]); N={}
for k_ in load([fs[0]])[2]: N[k_]=np.concatenate([load([f])[2][k_] for f in fs])
def dist(X,Q): d=np.sqrt(np.nanmean(((X[:,None,w]-Q[None,:,w])/SC)**2,(2,3))); d[~np.isfinite(X[:,93:112]).all((1,2))]=9; return d   # must last until 11.2 s
dF=dist(X0,RF).min(1); dO=dist(X0,RO).min(1); d1=dist(X1,RO).min(1); inner=[np.sqrt(np.nanmean(((RF[i,w]-RF[j,w])/SC)**2)) for i in range(4) for j in range(i)]
print("distance between the real s39000 runs themselves: %.1f-%.1f ; real joined to nearest s39000 run %.1f"%(min(inner),max(inner),dist(np.pad(RO,((0,0),(0,0),(0,0))),RF).min(1).mean()))
late,early=out(G,A); al=~early[0]
print("simulated robots %d; s39000 nearer to the real failures than to the real successes: %d ; within distance 1.5 / 2 of a real failure: %d / %d"%(len(dF),(dF<dO).sum(),(dF<1.5).sum(),(dF<2).sum()))
ez=X0[:,108,5]; hz=X0[:,104,2]; like=(dF<dO)&(dF<2.5); print("robot-like (nearer to failures, < 2.5): %d ; of these s39000 lost %d, joined finishes %d, both %d ; joined distance to its real runs median %.1f (all robots %.1f)"%(like.sum(),(like&~G[0]).sum(),(like&G[1]).sum(),(like&~G[0]&G[1]).sum(),np.median(d1[like]),np.median(d1)))
beh=(ez>15)&(hz>5); print("signature: long axis > +15 deg behind at 10.9 s and block > 5 mm high at 10.5 s: %d ; s39000 lost %d ; joined finishes %d ; both %d"%(beh.sum(),(beh&~G[0]).sum(),(beh&G[1]).sum(),(beh&~G[0]&G[1]).sum()))
K=[k for k in N if not k.startswith("rel")]; Xd=np.array([N[k] for k in K]).T; Xs=(Xd-Xd.mean(0))/Xd.std(0); s=np.isfinite(dF)&(dF<9)
for lab,y in (("nearness to the real failures",-(dF)),("signature",beh.astype(float)),("long-axis error at 10.9 s",np.clip(ez,-40,60)),("height at 10.5 s",np.clip(hz,-40,40))):
    q=s&np.isfinite(y); c=np.array([np.corrcoef(Xs[q][:,i],y[q])[0,1] for i in range(len(K))]); o=np.argsort(-abs(c))[:12]; print("%-30s"%lab," ".join("%s %+.2f"%(K[i],c[i]) for i in o))
