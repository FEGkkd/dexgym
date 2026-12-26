# first turn: block behind the reference about its long axis (deg) at 2.5..4.5 s, replay in the simulator against the robot
import numpy as np,glob,sys
from scipy.spatial.transform import Rotation as R
W='/DATA/dexgym/wristobs/'; b=np.load(W+'code/artifacts/cube_new1/deploy/new1_v_42000_low.npz'); ref=b['object_ref'] if 'object_ref' in b.files else None
T=(2.5,2.75,3,3.25,3.5,4,4.5)
def spin(c): M=R.from_quat(c[:,3:7]); return np.r_[0,np.cumsum((M[:-1].inv()*M[1:]).as_rotvec(degrees=True)[:,2])]
def at(x): return [x[int(t*50)]-x[60] if len(x)>int(t*50) else np.nan for t in T]
print('turn about the long axis since 1.2 s, at',T); 
for r in 'abcdxysG': print('robot',r,*("%5.0f"%v for v in at(spin(np.load(W+f'tmp/why/rep/{r}_cube.npy')))))
for tag in sys.argv[1:]:
    for r in list('abcdxysG')+['vclosed']:
        F=glob.glob(W+f'code/artifacts/cube_new1/sim2sim/{tag}/'+(f'*_{r}/hands.npz' if r!='vclosed' else 'vclosed__*/hands.npz')); X=[at(spin(np.load(f)['cube'])) for f in F]
        if X: X=np.array(X); print(tag,'%-7s'%r,len(X),*("%5.0f"%v for v in np.nanmedian(X,0)),'| 10-90 % at 3.0:',*("%.0f"%v for v in np.nanpercentile(X[:,2],[10,90])))
