# when do the failed and the successful runs part between 5.6 and 7.9 s? noon (39000) | successes that were on track at 5.8 s (164458 164723) | the other three
from lib import *; from q4 import blk
Wm=WR[:3,:3]; G={'noon':NOON,'succ on track':['164458','164723'],'succ behind':['163822','164134','164342']}; O={r:rec(r) for g in G.values() for r in g}
T=[280,290,300,310,320,330,340,350,360,370,376,380,384,388]
def feat(o):
    c=np.degrees(o['cmd'][:,14:]); q=np.degrees(o['joints'][:,14:]); n=len(c); g=np.minimum(np.maximum(np.arange(n)-9,0),704); d={}
    for j in (20,21,22,23,32,33,34,35): d['cmd '+J[j]]=c[:,j]; d['load '+J[j]]=c[:,j]-q[:,j]
    for h,H in ((0,'L'),(1,'R')):
        cw=o['cmd'][:,7*h:7*h+7]; w=o['wrist'][:,h]; r=wref[g,h]
        for k,x in enumerate('xyz'): d[f'{H} wrist cmd {x}']=(1e3*(cw[:,:3]-r[:,:3])@Wm.T)[:,k]; d[f'{H} wrist {x}']=(1e3*(w[:,:3]-r[:,:3])@Wm.T)[:,k]
        rr=np.degrees((R.from_quat(w[:,3:])*R.from_quat(r[:,3:]).inv()).as_rotvec())@Wm.T
        for k,x in enumerate('xyz'): d[f'{H} wrist rot {x}']=rr[:,k]
    b,ok=blk(o); w=o['wrist'][:,1]; qi=R.from_quat(w[:,3:]).inv(); p=1e3*qi.apply(b[:,:3]-w[:,:3]); pr=1e3*R.from_quat(wref[g,1,3:]).inv().apply(oref[g,:3]-wref[g,1,:3]); a=(qi*R.from_quat(b[:,3:])); ar=R.from_quat(wref[g,1,3:]).inv()*R.from_quat(oref[g,3:7]); e=(a*ar.inv()).as_rotvec(degrees=True)
    for k,x in enumerate('xyz'): d[f'block in R hand {x}']=(p-pr)[:,k]; d[f'block in R hand rot {x}']=e[:,k]
    return d
D={r:feat(o) for r,o in O.items()}; K=list(D['130614'])
m=lambda g,k,t: np.array([D[r][k][t-2:t+3].mean() for r in G[g]])
print('time       ',' '.join('%11.2f'%(t/50) for t in T)); print('noon a/b | on track a/b, separated = gap between the two groups larger than twice their inner spread')
for k in K:
    row=[]; any_=0
    for t in T:
        a,b=m('noon',k,t),m('succ on track',k,t); sep=abs(a.mean()-b.mean())>2*max(np.ptp(a),np.ptp(b),.6); any_+=sep; row.append('%4.0f|%4.0f%s '%(a.mean(),b.mean(),'*' if sep else ' '))
    if any_>=4: print('%-22s'%k,' '.join('%11s'%x for x in row),' behind:',' '.join('%.0f'%m('succ behind',k,t).mean() for t in T))
