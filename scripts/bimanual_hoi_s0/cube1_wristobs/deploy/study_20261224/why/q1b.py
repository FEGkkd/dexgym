# first turn on the robot, x41000 (stuck) against 39000 (7 runs + 16:35 until 3.0 s): what the fingers press, where the right wrist is, how much the block turns
from lib import *; from q4 import blk,err
Wm=WR[:3,:3]; G={'39':NOON+SUC,'39f':H1F,'x41':X41}; T=[90,100,110,120,130,140,150,160,170,180,200,215]
O={r:rec(r) for g in G.values() for r in g}; D={}
for r,o in O.items():
    n=len(o['cmd']); g=np.minimum(np.maximum(np.arange(n)-9,0),704); c=np.degrees(o['cmd'][:,14:]); q=np.degrees(o['joints'][:,14:]); b,ok=blk(o); mm,rv=err(b); d={}
    for j in range(40): d['cmd '+J[j]]=c[:,j]; d['load '+J[j]]=c[:,j]-q[:,j]
    for h,H in ((0,'L'),(1,'R')):
        w=o['wrist'][:,h]; k0=(np.abs(w[:,3:]).sum(1)>0); w=np.where(k0[:,None],w,wref[g,h]); r0=wref[g,h]; x=(1e3*(w[:,:3]-r0[:,:3])@Wm.T); rr=np.degrees((R.from_quat(w[:,3:])*R.from_quat(r0[:,3:]).inv()).as_rotvec())@Wm.T
        cw=o['cmd'][:,7*h:7*h+3]; y=1e3*(cw-r0[:,:3])@Wm.T
        for k,a in enumerate('xyz'): d[f'{H} wrist {a}']=x[:,k]; d[f'{H} wrist cmd {a}']=y[:,k]; d[f'{H} wrist rot {a}']=rr[:,k]
    d['block behind long axis']=rv[:,2]; d['block other axes']=np.linalg.norm(rv[:,:2],axis=1); d['block pos err mm']=mm; bp=1e3*(b[:,:3]-oref[g,:3])@Wm.T
    for k,a in enumerate('xyz'): d['block '+a]=bp[:,k]
    D[r]=d
print('time (s)              ',' '.join('%11.1f'%(t/50) for t in T)); print('median of 7 runs of 39000 | 16:35 | mean of 2 runs of x41000; * = the two x41000 runs outside the range of the seven and further than 1.5 x that range')
for k in D['130614']:
    row=[]; s=0
    for t in T:
        a=np.array([D[r][k][t-2:t+3].mean() for r in G['39']]); f=D['163538'][k][t-2:t+3].mean() if t<150 else np.nan; b=np.array([D[r][k][t-2:t+3].mean() for r in X41]); lo,hi=a.min(),a.max(); w=max(hi-lo,1.); sep=(b.min()>hi+.5*w or b.max()<lo-.5*w); s+=sep; row.append('%3.0f|%3.0f|%3.0f%s'%(np.median(a),f,b.mean(),'*' if sep else ' '))
    if s>=3 or k.startswith('block'): print('%-22s'%k,' '.join('%11s'%x.replace('nan','  -') for x in row))
