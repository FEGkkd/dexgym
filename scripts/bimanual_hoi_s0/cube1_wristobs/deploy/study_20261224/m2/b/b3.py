# many quantities, 3.0-5.2 s: which separates lag / no lag, with max-statistic permutation test over all quantities at that time and over all times
from b1 import *; from itertools import combinations
Wm=WR[:3,:3]
def feat(o):
    c=np.degrees(o['cmd'][:,14:]); q=np.degrees(o['joints'][:,14:]); n=len(c); g=np.minimum(np.maximum(np.arange(n)-9,0),704); d={}
    for j in range(40): d['cmd '+J[j]]=c[:,j]; d['ang '+J[j]]=q[:,j]; d['load '+J[j]]=c[:,j]-q[:,j]
    b,ok=blk(o); e,p,_=rot(o)
    for k,x in enumerate('xyz'): d['block err rot '+x]=e[:,k]; d['block err pos '+x]=p[:,k]
    for h,H in ((0,'L'),(1,'R')):
        cw=o['cmd'][:,7*h:7*h+7]; w=o['wrist'][:,h]; r=wref[g,h]
        rr=np.degrees((R.from_quat(w[:,3:])*R.from_quat(r[:,3:]).inv()).as_rotvec())@Wm.T; rc=np.degrees((R.from_quat(cw[:,3:])*R.from_quat(r[:,3:]).inv()).as_rotvec())@Wm.T
        qi=R.from_quat(w[:,3:]).inv(); pb=1e3*qi.apply(b[:,:3]-w[:,:3]); pr=1e3*R.from_quat(r[:,3:]).inv().apply(oref[g,:3]-r[:,:3]); a=qi*R.from_quat(b[:,3:]); ar=R.from_quat(r[:,3:]).inv()*R.from_quat(oref[g,3:7]); eb=(a*ar.inv()).as_rotvec(degrees=True)
        for k,x in enumerate('xyz'):
            d[f'{H} wrist cmd pos {x}']=(1e3*(cw[:,:3]-r[:,:3])@Wm.T)[:,k]; d[f'{H} wrist pos {x}']=(1e3*(w[:,:3]-r[:,:3])@Wm.T)[:,k]; d[f'{H} wrist rot {x}']=rr[:,k]; d[f'{H} wrist cmd rot {x}']=rc[:,k]; d[f'block in {H} pos {x}']=(pb-pr)[:,k]; d[f'block in {H} rot {x}']=eb[:,k]
    d['pose age']=o['info'][:,2]; d['pose held']=o['info'][:,3]*5.
    return d
if __name__=='__main__':
    RUN=LAG+NO; F_={r:feat(O[r]) for r in RUN}; K=list(F_[RUN[0]]); T=list(range(10,40,10))+list(range(60,190,20))+list(range(180,275,5))
    A=np.array([[[F_[r][k][t-2:t+3].mean() for k in K] for t in T] for r in RUN])     # run, time, quantity
    floor=np.array([.7]*len(K)); lab=np.array([r in LAG for r in RUN]); P=[np.isin(np.arange(12),c) for c in combinations(range(12),7)]
    def stat(l): a,b=A[l],A[~l]; s=np.sqrt((a.var(0)*l.sum()+b.var(0)*(~l).sum())/10+floor**2); return (a.mean(0)-b.mean(0))/s
    S0=stat(lab); M=np.array([np.abs(stat(l)).max(1) for l in P]); allmax=M.max(1); wmax=M[:,[i for i,t in enumerate(T) if t<=235]].max(1)
    print(len(K),'quantities,',len(T),'times,',len(P),'relabelings; max statistic per time: observed, share of relabelings at least as large; best quantities')
    for i,t in enumerate(T):
        o_=np.argsort(-np.abs(S0[i]))[:6]; print('%.2f s  max %.1f p=%.3f |'%(t/50,np.abs(S0[i]).max(),(M[:,i]>=np.abs(S0[i]).max()-1e-9).mean()),'; '.join('%s %.1f (%.1f vs %.1f)'%(K[j],S0[i,j],A[lab][:,i,j].mean(),A[~lab][:,i,j].mean()) for j in o_))
    e=[i for i,t in enumerate(T) if t<=205]; print('up to 4.10 s, over all times: max %.1f p=%.3f'%(np.abs(S0[e]).max(),(M[:,e].max(1)>=np.abs(S0[e]).max()-1e-9).mean()))
    np.savez('feat.npz',A=A,K=np.array(K),T=np.array(T),runs=np.array(RUN),lab=lab)
