# closed-loop MuJoCo batches: per variant lag counts
from simturn import *; from collections import defaultdict
G=defaultdict(list)
for _,n,h in loadg(sys.argv[1:]): z=zerr(h['cube']); G[n.split('__')[0]].append([z[t] if len(z)>t else np.nan for t in (185,205,225,245,265,275,290)])
for v,x in G.items(): x=np.array(x); print('%-14s behind >18 at 4.5 s %2d, >30 at 5.5 s %2d, not there at 5.5 %d of %d | median error 3.7..5.8 s'%(v,(x[:,2]<-18).sum(),(x[:,5]<-30).sum(),np.isnan(x[:,5]).sum(),len(x)),' '.join('%.0f'%q for q in np.nanmedian(x,0)))
