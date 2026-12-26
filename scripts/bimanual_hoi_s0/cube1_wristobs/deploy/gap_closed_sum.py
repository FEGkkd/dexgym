# gapc_sum.py TAG: how often the policy finishes, passes the first turn, and why it stops, per group
import json,numpy as np,sys,os
from collections import defaultdict,Counter; from scipy.spatial.transform import Rotation as Rot
O='/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/'+sys.argv[1]; R=json.load(open(O+'/stick.json')); D=defaultdict(list)
def turn(c): M=Rot.from_quat(c[:,3:7]); return np.r_[0,np.cumsum((M[:-1].inv()*M[1:]).as_rotvec(degrees=True)[:,2])]
for r in sorted(R,key=lambda r:r['name']):
    g=r['name'].split('_')[1]
    if 'error' in r: D[g].append(None); print(r['error'][-300:]); continue
    z=np.load(O+'/'+r['name']+'/hands.npz'); t=turn(z['cube']); F=z['force'][50:200]; on=F[:,:10]>.2; D[g].append((r['name'],len(t)/50,t[min(200,len(t)-1)],r['result'],r['rot_med'],np.median(F[:,11:21][on]) if on.any() else 0))
for g,v in D.items():
    w=[x for x in v if x]; print('%-5s complete %d/%d | first turn passed (over 60 deg at 4 s) %d | stops'%(g,sum(x[3]=='end' for x in w),len(v),sum(x[2]>60 for x in w)),dict(Counter(x[3] for x in w)),'| turn at 4 s',sorted(int(x[2]) for x in w),'| stopped at s',sorted(round(x[1],1) for x in w if x[3]!='end'),'| median angle error %.0f deg, depth %.1f mm'%(np.median([x[4] for x in w]),np.median([x[5] for x in w])))
