# the block in the replays of the failed robot runs' own commands (let go at 9.4 s), per friction, against the robot: error about the long axis / other axes / position
from lib import *; from whysum import runs; from q4 import blk; from collections import defaultdict
def e_(c,i,late=0): g=min(max(i-9-late,0),704); r=(R.from_quat(oref[g,3:7]).inv()*R.from_quat(c[i,3:7])).as_rotvec(degrees=True); return np.r_[r[2],np.linalg.norm(r[:2]),1e3*np.linalg.norm(c[i,:3]-oref[g,:3])]
T=[475,490,500,510,525,540,550,560,575,590]; print('time',' '.join('%12.1f'%(t/50) for t in T)); 
for r in NOON+SUC: c,_=blk(rec(r)); print('robot %-14s'%r,' '.join('%12s'%'%4.0f|%2.0f|%2.0f'%tuple(e_(c,t+2,2)) if t+2<len(c) else '-' for t in T))
G=defaultdict(list)
for g in sys.argv[1:]:
    for v,c,h in runs(g): G[g.split('_x')[0]+' '+v].append(h['cube'])
for k,V in G.items(): print('%-26s n %d'%(k,len(V)),' '.join('%12s'%'%4.0f|%2.0f|%2.0f'%tuple(np.nanmedian([e_(c,t) if len(c)>t else [np.nan]*3 for c in V],0)) for t in T),'dropped %d'%sum(len(c)<595 for c in V))
