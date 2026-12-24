# bimodality of the turn at 4.5 s and 5.5 s on the robot; loads at 4.0-4.5; Rmiddle angle error hint: does the real right middle finger differ from simulation in the way that raises the lag?
from b1 import *
for t in (185,205,215,225,240,275):
    z=np.sort([rot(O[r])[0][t-1:t+2,2].mean() for r in LAG+NO]); g=np.diff(z); k=g.argmax(); print('%.2f s'%(t/50),' '.join('%.0f'%v for v in z),'| largest gap %.0f between %.0f and %.0f; gap / rest of the range %.2f'%(g[k],z[k],z[k+1],g[k]/(z[-1]-z[0]-g[k])))
# the block's placement and the lag in the simulated robots (r1: 3072, friction 0.3-0.5, hands as measured; w1+w2: wide)
for f in (['r1'],['w1','w2']):
    Z=[np.load(W+f'tmp/m2/b/{x}.npz') for x in f]; rec=np.concatenate([z['rec'] for z in Z]); st=np.concatenate([z['start'] for z in Z]); al=rec[:,55,-1]>0; l=al&(rec[:,55,2]<-35); mm=np.linalg.norm(st[:,:3],axis=1); dg=np.linalg.norm(st[:,3:],axis=1)
    for nm,x in (('offset mm',mm),('offset deg',dg)): q=np.percentile(x,(25,75)); print(f,nm,'lag, lowest quarter (<%.1f) %.1f %%, highest (>%.1f) %.1f %%'%(q[0],100*l[x<q[0]].mean(),q[1],100*l[x>q[1]].mean()))
