# the two robot runs of x41000 alone: when do they fall behind in the first turn, against the 12 runs of s39000
from b1 import *
T=[90,100,110,115,120,125,130,140,150,160,165,170,175,180,185,190,200]
print('long-axis error | time'.ljust(24),' '.join('%4.1f'%(t/50) for t in T))
for r in ('160922','161133'): e,p,ok=rot(rec(r)); print('x41000',r,' '*9,' '.join('%4.0f'%e[t,2] if len(e)>t else '   -' for t in T))
Z=np.array([[rot(O[r])[0][t,2] for t in T] for r in LAG+NO]); print('s39000 lowest of 12     ',' '.join('%4.0f'%v for v in Z.min(0))); print('s39000 highest of 12    ',' '.join('%4.0f'%v for v in Z.max(0)))
rt=np.r_[0,np.cumsum((R.from_quat(oref[:-1,3:7]).inv()*R.from_quat(oref[1:,3:7])).as_rotvec(degrees=True)[:,2])]; print('reference turn          ',' '.join('%4.0f'%(rt[t-9]-rt[81]) for t in T))
