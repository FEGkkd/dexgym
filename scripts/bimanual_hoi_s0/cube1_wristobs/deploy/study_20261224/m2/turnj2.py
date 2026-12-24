import numpy as np,glob
from scipy.spatial.transform import Rotation as R
W='/DATA/dexgym/wristobs/'; run={'a':'20261224T201827','b':'20261224T201943','c':'20261224T202123','d':'20261224T202256'}
F=['th','ix','md','rg','lt']; N=[('L' if j<20 else 'R')+F[(j%20)//4]+str(j%4+1) for j in range(40)]
S={}; Q={}; C={}
for r,n in run.items():
    S[r]=[np.degrees(np.load(f)['hands'][:240]) for f in glob.glob(W+f'code/artifacts/cube_new1/sim2sim/rep4_x1/v__*_{r}/hands.npz')]
    Q[r]=np.degrees(np.load(W+'tmp/flip/runs/'+n+'/joints.npy')[:240,14:]); C[r]=np.degrees(np.load(W+'tmp/flip/runs/'+n+'/cmd.npy')[:240,14:])
a=S['a'][0]; print('sim columns: first 40 = command?',np.abs(a[5:200,:40]-C['a'][5:200]).mean().round(2),' second?',np.abs(a[5:200,40:]-C['a'][5:200]).mean().round(2))
k0=0 if np.abs(a[5:200,:40]-C['a'][5:200]).mean()>np.abs(a[5:200,40:]-C['a'][5:200]).mean() else 40
print('joint: robot-sim angle (deg) at 2.2 2.4 2.6 2.8 3.0 3.2 s | robot spread | command-robot at 2.8 | command-sim at 2.8 ; only joints with |difference|>6 somewhere')
K=[110,120,130,140,150,160]; O=[]
for j in range(40):
    d=np.array([[Q[r][k,j]-np.median([s[min(k+1,239),k0+j] for s in S[r]]) for k in K] for r in run]); m=np.median(d,0)
    if np.abs(m).max()>.8: O.append((-np.abs(m).max(),N[j],m,d.std(0).max(),np.median([C[r][140,j]-Q[r][140,j] for r in run]),np.median([C[r][140,j]-np.median([s[141,k0+j] for s in S[r]]) for r in run])))
for o in sorted(O,key=lambda o:o[0]): print('%-5s'%o[1],*("%6.1f"%v for v in o[2]),'| %.1f | %6.1f | %6.1f'%o[3:])
