# 8.4 to 11.4 s: what separates noon (39000) from all five successes; and what the other networks command on the noon observations of 9.4-10.6 s
from q2b import *; from q1 import own_filtered,SC
if True:
    T2=[420,430,440,450,460,470,480,490,500,510,520,530,540,550,560,570]
    print('\ntime                  ',' '.join('%8.1f'%(t/50) for t in T2)); hits=[]
    def ext(o):
        d=feat(o); c=np.degrees(o['cmd'][:,14:]); q=np.degrees(o['joints'][:,14:])
        for j in range(40): d['cmd '+J[j]]=c[:,j]; d['load '+J[j]]=c[:,j]-q[:,j]
        return d
    E={r:ext(rec(r)) for r in NOON+SUC}
    for k in E['130614']:
        row=[];sc=0
        for t in T2:
            a=np.array([E[r][k][t-2:t+3].mean() for r in NOON]); b=np.array([E[r][k][t-2:t+3].mean() for r in SUC]); sep=(a.min()>b.max() or a.max()<b.min()) and abs(a.mean()-b.mean())>2*max(np.ptp(a),b.std()*1.5,.7); row.append('%3.0f|%3.0f%s'%(a.mean(),b.mean(),'*' if sep else ' ')); sc+=sep*(t<=520)
        if sc>=2: print('%-22s'%k,' '.join('%8s'%x for x in row))
