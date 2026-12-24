import numpy as np,glob,sys,collections
from scipy.spatial.transform import Rotation as R
W='/DATA/dexgym/wristobs/'; T=(2.5,2.75,3,3.25,3.5,4,4.5)
def spin(c): M=R.from_quat(c[:,3:7]); return np.r_[0,np.cumsum((M[:-1].inv()*M[1:]).as_rotvec(degrees=True)[:,2])]
def at(x): return [x[int(t*50)]-x[60] if len(x)>int(t*50) else np.nan for t in T]
for grp,lab in (('abcd','v42000'),('xy','x41000'),('sG','s39000')):
    q=[at(spin(np.load(W+f'tmp/why/rep/{r}_cube.npy'))) for r in grp]; print('%-22s'%('robot '+lab),*("%5.0f"%v for v in np.median(q,0)))
G=collections.defaultdict(list)
for tag in sys.argv[1:]:
    for f in glob.glob(W+f'code/artifacts/cube_new1/sim2sim/{tag}/*/hands.npz'):
        n=f.split('/')[-2]; G[tag,n.split('__')[0],{'a':'v42','b':'v42','c':'v42','d':'v42','x':'x41','y':'x41','s':'s39','G':'s39'}.get(n[-1],'-')].append(at(spin(np.load(f)['cube'])))
for k,X in sorted(G.items()): X=np.array(X); print('%-22s'%' '.join(k[1:]),*("%5.0f"%v for v in np.nanmedian(X,0)),' n',len(X),' min-max at 3.0: %.0f..%.0f'%(np.nanmin(X[:,2]),np.nanmax(X[:,2])))
