import sys,numpy as np
from reg import Jn,Fi
Z=[np.load(f'/DATA/dexgym/wristobs/tmp/m2/b/{f}.npz') for f in ('w1','w2')]; cat=lambda k: np.concatenate([z[k] for z in Z]); rec=cat('rec'); n=len(rec); al=rec[:,55,-1]>0
Wo=cat('WB').reshape(n,6)*np.tile([1,1,-1.],2); st=cat('start'); X=np.c_[cat('FR'),cat('ST'),cat('Z'),Wo,Wo[:,:3]-Wo[:,3:],st]; K=['mu '+f for f in Fi]+['strength '+f for f in Fi]+['zero '+j for j in Jn]+['hand '+a+b for a in 'LR' for b in 'xyz']+['hand L-R '+b for b in 'xyz']+['start '+a for a in ('x','y','z','rx','ry','rz')]
late=al&(rec[:,55,2]<-35); early=rec[:,45,2]<-20; print('n',n,'alive at 5.5',al.sum())
for k in (40,41,42,43): h=rec[:,k,5]; print('height error at %.1f s: 5/50/95/99 %% %s'%(k/10,' '.join('%.0f'%v for v in np.percentile(h,(5,50,95,99)))))
h=rec[:,41,5]
for a,b in ((-99,-5),(-5,0),(0,5),(5,10),(10,15),(15,60)): s=(h>=a)&(h<b)&al; print('height error at 4.1 s %3d..%3d mm: n %4d, lag at 5.5 s %.0f %%, robot type %.0f %%'%(a,b,s.sum(),100*late[s].mean(),100*(late&early)[s].mean()))
for nm,y in (('height at 4.1 s',h),('robot-type lag',(late&early)*1.),('rz at 4.5 s',rec[:,45,2])):
    t=np.array([np.corrcoef(X[al,i],y[al])[0,1]*np.sqrt(al.sum()) for i in range(X.shape[1])]); print(nm,':',', '.join('%s %.0f'%(K[i],t[i]) for i in np.argsort(-np.abs(t))[:14]))
# how the lag rate depends on the two hand offsets (lab, mm) together
x,y=X[:,K.index('hand L-R x')],X[:,K.index('hand L-R y')]; print('robot-type lag % by hand L-R x (rows) and y (columns)'); by=[-99,0,4,8,99]; bx=[-99,-2,2,6,99]
for i in range(4): print('  x %3d..%3d'%(bx[i],bx[i+1]),' '.join('%5.0f/%4d'%(100*(late&early)[s].mean(),s.sum()) for j in range(4) for s in [(x>bx[i])&(x<=bx[i+1])&(y>by[j])&(y<=by[j+1])&al]),'| any lag',' '.join('%4.0f'%(100*late[s].mean()) for j in range(4) for s in [(x>bx[i])&(x<=bx[i+1])&(y>by[j])&(y<=by[j+1])&al]))
