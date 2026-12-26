# 39000 alone (all runs that got past 9 s) against the joined policy: block error about its axes and what separates the two groups between 8.8 and 12.6 s
import lib,sys; from lib import *; from q4 import blk; from q2b import feat
FAIL=[r for r in sys.argv[1].split(',')]; OK='163822 164134 164342 164458 164723 172811 173151'.split()
O={r:rec(r) for r in FAIL+OK}
def rot(o):
    b,ok=blk(o); n=len(b); g=np.minimum(np.maximum(np.arange(n)-9,0),704); e=np.degrees((R.from_quat(oref[g,3:7]).inv()*R.from_quat(b[:,3:])).as_rotvec()); p=1e3*(b[:,:3]-oref[g,:3])@WR[:3,:3].T; return e,p
print('block error about its own axes x y z (deg), long axis = z, and height (mm)')
T=[400,425,440,460,475,490,500,510,520,530,540,550,560,575,600,625,650,700]
print('time'.ljust(8),' '.join('%13.1f'%(t/50) for t in T))
for r in FAIL+OK:
    e,p=rot(O[r]); print(r.ljust(8),' '.join('%13s'%('%d %d %d|%d'%(*e[t-2:t+3].mean(0).round(),round(p[t-2:t+3,2].mean()))) if t+3<len(e) else ' '*13 for t in T))
def ext(o):
    d=feat(o); c=np.degrees(o['cmd'][:,14:]); q=np.degrees(o['joints'][:,14:])
    for j in range(40): d['cmd '+J[j]]=c[:,j]; d['load '+J[j]]=c[:,j]-q[:,j]
    return d
E_={r:ext(o) for r,o in O.items()}; T2=list(range(430,631,10)); print('\nmean of 39000 | mean of joined; * = the two groups do not overlap and differ by more than 1.5 x their spread'); print(' '*22,' '.join('%8.1f'%(t/50) for t in T2)); rows=[]
for k in E_[FAIL[0]]:
    row=[]; sc=0; first=None
    for t in T2:
        a=np.array([E_[r][k][t-2:t+3].mean() for r in FAIL if len(E_[r][k])>t+3]); b=np.array([E_[r][k][t-2:t+3].mean() for r in OK]); s=(a.min()>b.max() or a.max()<b.min()) and abs(a.mean()-b.mean())>1.5*max(a.std(),b.std(),.6); sc+=s
        if s and first is None: first=t/50
        row.append('%3.0f|%3.0f%s'%(a.mean(),b.mean(),'*' if s else ' '))
    if sc>=3: rows.append((first,k,row))
for f,k,row in sorted(rows,key=lambda x:x[0]): print('%-22s'%k,' '.join('%8s'%x for x in row))
