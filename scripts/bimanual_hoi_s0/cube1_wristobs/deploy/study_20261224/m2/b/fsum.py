# full-length MuJoCo batches: success as in score.py and the lag
from simturn import *; from collections import defaultdict
G=defaultdict(dict)
for a,n,h in loadg(sys.argv[1:]):
    z=zerr(h['cube']); e=h['err']; k=len(e); ok=k>=714 and np.median(e[-5:,1])<=30 and e[-5:,0].max()<60; G[n.split('__')[0]][n.split('__')[1]]=(ok,k,z[225] if k>225 else np.nan,z[275] if k>275 else np.nan)
for v,x in G.items(): X=list(x.values()); print('%-10s success %d of %d | behind >18 at 4.5 s %d, lag >30 at 5.5 s %d | lost before 3.5 / 5.8 / 9 s / later %d %d %d %d'%(v,sum(q[0] for q in X),len(X),sum(q[2]<-18 for q in X),sum(q[3]<-30 for q in X),sum(q[1]<175 for q in X),sum(175<=q[1]<290 for q in X),sum(290<=q[1]<450 for q in X),sum(450<=q[1]<714 for q in X)))
