# block of the lab replay against the robot: turn about the long axis and position, per contact setting
import numpy as np,sys,glob,os; from collections import defaultdict; from scipy.spatial.transform import Rotation as Rot
O,H=sys.argv[1:3]; T=[120,140,150,160,170,180,190,200,210,230]; D=defaultdict(dict)
def turn(c):
    M=Rot.from_quat(c[:,3:7]); return np.r_[0,np.cumsum((M[:-1].inv()*M[1:]).as_rotvec(degrees=True)[:,2])]
Q={k:np.load(f'{H}/{k}_cube.npy') for k in sorted(os.path.basename(x)[0] for x in glob.glob(H+'/?_cube.npy'))}
for k in sorted(os.path.basename(x)[0] for x in glob.glob(H+'/?_cube.npy')): t=turn(Q[k]); print('robot',k,[int(round(np.median(t[max(x-2,0):x+3]))) if x<len(t) else None for x in T])
for f in sorted(glob.glob(O+'/*/hands.npz')):
    n=os.path.basename(os.path.dirname(f)); s,k=n.rsplit('_',1); c=np.load(f)['cube']; m=min(len(c),len(Q[k]),240); a=Rot.from_quat(c[:m,3:7]); b=Rot.from_quat(Q[k][:m,3:7]); e=np.degrees((a.inv()*b).magnitude()); D[s][k]=(e[100:m].mean(),1e3*np.linalg.norm(c[100:m,:3]-Q[k][100:m,:3],axis=1).mean(),[int(round(turn(c)[x])) if x<len(c) else None for x in T],len(c))
for s,v in sorted(D.items(),key=lambda x:np.mean([y[0] for y in x[1].values()])): print(s.ljust(10),'angle to the robot block, mean of ticks 100-240: %3.0f deg'%np.mean([y[0] for y in v.values()]),{k:'%.0f deg %.0f mm'%y[:2] for k,y in v.items()},'|',{k:y[2] for k,y in v.items()})
