# turn.py GROUP...: first turn: runs whose block is more than 20 / 30 deg behind about its long axis at 3.0, 3.6 and 4.4 s, median; right wrist height at 2.4 s
from lib import *; from whysum import runs; from collections import defaultdict
def rv(c,i,late=0): g=min(max(i-9-late,0),704); return (R.from_quat(oref[g,3:7]).inv()*R.from_quat(c[i,3:7])).as_rotvec(degrees=True)
G=defaultdict(list)
for a in sys.argv[1:]:
    for v,c,h in runs(a): G[(a if a==v else a.split('_x')[-1].split('_')[0]+' '+v)].append(h)
print('%-28s %4s | behind about the long axis, median deg at 2.8 3.0 3.6 4.0 4.4 s | total error >30 deg at 4.4 s or lost'%('variant','n'))
for k,V in G.items():
    e=np.array([[rv(h['cube'],i)[2] if len(h['cube'])>i else np.nan for i in (140,150,180,200,220)] for h in V]); bad=sum(len(h['cube'])<=220 or np.median(h['err'][215:221,1])>30 for h in V)
    print('%-28s %4d |'%(k,len(V)),' '.join('%4.0f'%x for x in np.nanmedian(e,0)),'| %d of %d'%(bad,len(V)))
