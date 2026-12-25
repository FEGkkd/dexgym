"""block_height.py: pose of the block in the second turn, robot against exam runs of the same policy (tracks sa2n2_*, made with JIT=.8,1.6 NAME=n2 slide.py sa2)."""
import sys, os
from hand import *
import glob
np.set_printoptions(precision=1,suppress=True,linewidth=230); K=np.arange(185,246,5); print('time',K/50)
for q in ('k8_22000','fc_46000','k6_20000'):
    O={}
    for n,G in (('robot',[str(DATA/f'tracks/{r}.npz') for r in RUNS[q]]),('exam',sorted(glob.glob(str(DATA/f'tracks/sa2n2_{q}__*.npz'))))):
        O[n]=[np.stack([W4@x for x in np.load(f)['M'].astype(float)]) for f in G]; O[n]=[x for x in O[n] if len(x)>300]
    print('==',q)
    R=[]
    for k in K:
        ref=Rot.from_matrix(np.stack([x[k][:3,:3] for x in O['exam']])).mean(); a=np.median([(ref.inv()*Rot.from_matrix(x[k][:3,:3])).as_rotvec(degrees=True) for x in O['robot']],0)
        h=lambda X,s: np.median([1000*(x[k][:3,3]+x[k][:3,:3]@[0,0,s*.05])[2] for x in X]); c=lambda X: np.median([1000*x[k][:3,3][2] for x in X]); low=lambda X: np.median([min(1000*(x[k][:3,3]+x[k][:3,:3]@[sx*.025,sy*.025,sz*.05])[2] for sx in(-1,1) for sy in(-1,1) for sz in(-1,1)) for x in X]); ax=np.median([x[k][:3,:3][:,2] for x in O['robot']],0)
        R.append([*a,h(O['robot'],-1)-h(O['exam'],-1),c(O['robot'])-c(O['exam']),h(O['robot'],1)-h(O['exam'],1),low(O['robot'])-low(O['exam']),*(100*ax)])
    R=np.array(R).T
    for n,r in zip(('robot turned from exam, block x deg','y','z (long axis)','height left(-z) end mm','height centre','height +z end','height lowest corner','long axis direction x100 lab x','y','z'),R): print(n.ljust(38),r)
