import sys,numpy as np
from reg import Jn,Fi
Z=[np.load(f'/DATA/dexgym/wristobs/tmp/m2/b/{f}.npz') for f in ('w1','w2')]; cat=lambda k: np.concatenate([z[k] for z in Z]); rec=cat('rec'); n=len(rec)
Wo=cat('WB').reshape(n,6)*np.tile([1,1,-1.],2); st=cat('start'); X=np.c_[cat('FR'),cat('ST'),cat('Z'),Wo,Wo[:,:3]-Wo[:,3:],st]; K=['mu '+f for f in Fi]+['strength '+f for f in Fi]+['zero '+j for j in Jn]+['hand '+a+b for a in 'LR' for b in 'xyz']+['hand L-R '+b for b in 'xyz']+['start '+a for a in ('x','y','z','rx','ry','rz')]
for nm,j,k,g in (('tilt rx at 3.0 s (robot 12)',0,30,12),('tilt rx at 3.6 s (robot 11)',0,36,11),('rz at 3.7 s (robot -18)',2,37,-18),('x at 3.9 s (robot +6)',3,39,6)):
    y=rec[:,k,j]; print(nm,'simulation 5/25/50/75/95 %%: %s; share beyond the robot value %.1f %%'%(' '.join('%.0f'%v for v in np.percentile(y,(5,25,50,75,95))),100*np.mean(y>g if g>0 else y<g)))
    t=np.array([np.corrcoef(X[:,i],y)[0,1]*np.sqrt(n) for i in range(X.shape[1])]); print('   ',', '.join('%s %.0f'%(K[i],t[i]) for i in np.argsort(-np.abs(t))[:10]))
