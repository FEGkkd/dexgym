from pathlib import Path
import json,numpy as np
from scipy.ndimage import distance_transform_edt
C=json.loads(Path('d435.json').read_text())
C['traces']={};C['timing_profiles']={}
for profile,f in [('normal','light/timing.json'),('load','valid/timing.json'),('busy','second.json')]:
 a=json.load(open(f))['cloud']
 s,t=np.array([r[:2] for r in a],np.int64).T
 assert all(0<r[2]<135000 for r in a) and np.all(np.diff(s)>0)
 if profile!='busy':
    ok=np.array([r[4]>.95 for r in a])
    lag=(s-np.array([r[3] for r in a],np.int64))/1e6
    lag=lag[distance_transform_edt(~ok,return_distances=False,return_indices=True)[0]]
    paired=lag.copy()
 else:
    ok=np.zeros(len(a),bool)
    # The low-overhead cloud-only probe did not record RGB. Transplant measured RGB lag.
    lag=np.resize(paired,len(a))
 s=(s-t[0])/1e6;t=(t-t[0])/1e6
 stat=lambda x:np.percentile(x,[5,50,95]).round(3).tolist()
 name=f'timing_{profile}.npz'
 np.savez(name,arrival=t,depth=s,color=s-lag,matched=ok)
 C['traces'][profile]=name
 grid=np.arange(0,t[-1],20)
 ix=np.searchsorted(t,grid,side='right')-1
 v=dict(n=len(a),matches=int(ok.sum()),hz=round(1000*(len(a)-1)/t[-1],3),age=stat(t-s),
        gap=stat(lag),control_age=stat(grid-s[ix]),control_rgb_age=stat(grid-s[ix]+lag[ix]),
        repeat=round(float(np.mean(np.diff(ix)==0)),4))
 C['timing_profiles'][profile]=v
 print(profile,v)
C.pop('timeline',None)
C['noise_source']='valid, stable pixels on a mixed scene in 120 frames, further 60 frames held out'
Path('d435.json').write_text(json.dumps(C,indent=2)+'\n')
