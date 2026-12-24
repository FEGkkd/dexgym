import numpy as np,glob
from scipy.spatial.transform import Rotation as R
np.set_printoptions(precision=1,suppress=True,linewidth=200)
W='/DATA/dexgym/wristobs/'; run={'a':'20261224T201827','b':'20261224T201943','c':'20261224T202123','d':'20261224T202256'}; K=[60,100,110,120,130,140,150,160]
med=lambda X:np.median(np.array(X),0)
RW,SW,RC,SC=[],[],[],[]
rel=lambda w,c:(R.from_quat(w[3:]).inv().apply(c[:3]-w[:3])*1e3)
face=lambda a,b:(R.from_quat(a[3:]).inv()*R.from_quat(b[3:]))   # rotation of b in a's axes
for r,n in run.items():
    w=np.load(W+'tmp/flip/runs/'+n+'/wrist.npy'); q=np.load(W+f'tmp/why/rep/{r}_cube.npy'); fs=glob.glob(W+f'code/artifacts/cube_new1/sim2sim/rep4_x1/v__*_{r}/path.npy')
    P=[np.load(f)[:,15:29].reshape(-1,2,7) for f in fs]; Z=[np.load(f.replace('path.npy','hands.npz'))['cube'] for f in fs]
    for k in K:
        RW.append((k,[w[k,i,:3]*1e3-med([p[min(k,len(p)-1),i,:3]*1e3 for p in P]) for i in (0,1)])); RC.append((k,q[k,:3]*1e3-med([z[k,:3]*1e3 for z in Z])))
        SW.append((k,[med([(R.from_quat(p[min(k,len(p)-1),i,3:]).inv()*R.from_quat(w[k,i,3:])).as_rotvec(degrees=True) for p in P]) for i in (0,1)])); SC.append((k,med([(R.from_quat(z[k,3:]).inv()*R.from_quat(q[k,3:])).as_rotvec(degrees=True) for z in Z]), [rel(w[k,i],q[k])-med([rel(p[min(k,len(p)-1),i],z[k]) for p,z in zip(P,Z)]) for i in (0,1)]))
print('robot minus simulation with the same commands, median of 4 runs')
for k in K:
    g=lambda L,j:med([x[1][j] for x in L if x[0]==k]); print('%.1f s'%(k/50),'left wrist mm',g(RW,0),'deg',g(SW,0),'| right wrist mm',g(RW,1),'deg',g(SW,1)); print('       block mm',med([x[1] for x in RC if x[0]==k]),'turn deg (block axes)',med([x[1] for x in SC if x[0]==k]),'| block in left hand',med([x[2][0] for x in SC if x[0]==k]),'in right hand',med([x[2][1] for x in SC if x[0]==k]))
