# which simulated robots look like the real one between 2.7 and 4.0 s, what they have in common, and how often they lag
from b1 import *; from reg import Jn,Fi
Wm=WR[:3,:3]; files=sys.argv[1].split(','); tk=[27,30,32,34,36,37,38,39]   # controls 5k
def robf(r):
    o=O[r]; e,p,_=rot(o,lat=0); b,_=blk(o); out=[]
    for k in tk:
        t=5*k; g=min(max(t-9,0),704); x=b[t+1:t+4]; ee=np.degrees((R.from_quat(oref[g,3:7]).inv()*R.from_quat(x[:,3:])).as_rotvec()).mean(0); pp=1e3*(x[:,:3]-oref[g,:3])@Wm.T; w=1e3*(o['wrist'][t,:,:3]-wref[g,:,:3])@Wm.T; out.append(np.r_[ee,pp.mean(0),w.ravel()])
    return np.array(out)
RB=np.array([robf(r) for r in LAG+NO]); 
Z=[np.load(W+f'tmp/m2/b/{f}.npz') for f in files]; cat=lambda k: np.concatenate([z[k] for z in Z]); rec=cat('rec'); n=len(rec); al=rec[:,45,9]>0 if rec.shape[2]==10 else rec[:,45,-1]>0
sim=rec[:,tk,:12]; zz=rec[:,:,2]; late=al&(zz[:,55]<-35); early=al&(zz[:,45]<-18)
nm=['rx','ry','rz','x','y','z','Lx','Ly','Lz','Rx','Ry','Rz']; print('robot mean of 12 runs | simulation median'); print('      ',' '.join('%9.1f'%(k/10) for k in tk))
for j,a in enumerate(nm): print(a.ljust(6),' '.join('%4.0f|%4.0f'%(RB[:,i,j].mean(),np.median(sim[:,i,j])) for i in range(len(tk))))
use=[0,1,2,3,4,5]; mu=RB.mean(0)[:,use]; sd=np.maximum(RB.std(0)[:,use],np.array([2.5,2.5,2.5,1.5,1.5,1.5])); d=np.sqrt((((sim[:,:,use]-mu)/sd)**2).mean((1,2))); drob=np.sqrt((((RB[:,:,use]-mu)/sd)**2).mean((1,2))); print('distance: robot runs %.2f-%.2f; simulation 1/10/50 %%: %.2f %.2f %.2f'%(drob.min(),drob.max(),*np.percentile(d,(1,10,50))))
o_=np.argsort(d); print('lag at 5.5 s >35 and behind >18 at 4.5 s by closeness:')
for a,b in ((0,60),(60,150),(150,300),(300,600),(600,1500),(1500,n)): i=o_[a:b]; print('  rank %4d-%4d dist %.2f: late %.0f %%, behind at 4.5 %.0f %%, both %.0f %%'%(a,b,d[i].mean(),100*late[i].mean(),100*early[i].mean(),100*(late&early)[i].mean()))
Wo=cat('WB').reshape(n,6)*np.tile([1,1,-1.],2); st=cat('start')
X=np.c_[cat('FR'),cat('ST'),cat('Z'),Wo,Wo[:,:3]-Wo[:,3:],st]; K=['mu '+f for f in Fi]+['strength '+f for f in Fi]+['zero '+j for j in Jn]+['hand '+a+b for a in 'LR' for b in 'xyz']+['hand L-R '+b for b in 'xyz']+['start '+a for a in ('x','y','z','rx','ry','rz')]
i=o_[:200]; s=(X[i].mean(0)-X.mean(0))/(X.std(0)/np.sqrt(len(i))); print('the 200 closest against all (lab axes, mm / deg):')
for j in np.argsort(-np.abs(s))[:18]: print('  %-18s z %5.1f  mean %.2f against %.2f, sd %.2f'%(K[j],s[j],X[i,j].mean(),X[:,j].mean(),X[:,j].std()))
for q,y in (('both (robot type)',late&early),('late only',late&~early)):
    t=np.array([np.corrcoef(X[:,j],y)[0,1]*np.sqrt(n) for j in range(X.shape[1])]); print('correlates of',q,'%.1f %%:'%(100*y.mean()),'; '.join('%s %.1f'%(K[j],t[j]) for j in np.argsort(-np.abs(t))[:12]))
np.savez('abc.npz',d=d,late=late,early=early,X=X,K=np.array(K))
