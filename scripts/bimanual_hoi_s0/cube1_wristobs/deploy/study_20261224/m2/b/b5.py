# before the start: placement in the hands, fingers, wrists, waiting; leave-one-run-out of the best single threshold and of a 1-nearest / logistic
from b3 import *
WAIT={'130614':35,'130909':7,'163822':25,'164134':16,'164342':70,'164458':27,'164723':29,'172811':22,'173151':39,'175227':63,'175429':62,'175638':42}
RUN=LAG+NO; lab=np.array([r in LAG for r in RUN]); F_={r:feat(O[r]) for r in RUN}; K=[k for k in F_[RUN[0]] if not k.startswith(('L wrist cmd','R wrist cmd','cmd'))]
X=np.array([[np.median(F_[r][k][0:15]) for k in K]+[WAIT[r]] for r in RUN]); K=K+['wait s']
P=[np.isin(np.arange(12),c) for c in combinations(range(12),7)]; fl=np.array([.3 if ('pos' in k) else .5 for k in K]); fl[-1]=5
def st(l,X): a,b=X[l],X[~l]; s=np.sqrt((a.var(0)*7+b.var(0)*5)/10+fl**2); return (a.mean(0)-b.mean(0))/s
s=st(lab,X); M=np.array([np.abs(st(l,X)) for l in P]); mx=M.max(1); print(len(K),'quantities; best |t|-like %.2f, family p=%.3f'%(np.abs(s).max(),(mx>=np.abs(s).max()-1e-9).mean()))
def auc(x): a,b=x[lab],x[~lab]; return np.mean([(p>q)+.5*(p==q) for p in a for q in b])
for j in np.argsort(-np.abs(s))[:14]: print('%-20s stat %5.2f single p=%.3f AUC %.2f |'%(K[j],s[j],(M[:,j]>=abs(s[j])-1e-9).mean(),auc(X[:,j])),' '.join('%.1f'%v for v in X[lab,j]),'||',' '.join('%.1f'%v for v in X[~lab,j]))
print('block placement (own axes / hands):')
for k in ['block err pos x','block err pos y','block err pos z','block err rot x','block err rot y','block err rot z','block in L pos x','block in L pos y','block in L pos z','wait s']: j=K.index(k); print('%-18s AUC %.2f |'%(k,auc(X[:,j])),' '.join('%5.1f'%v for v in X[lab,j]),'||',' '.join('%5.1f'%v for v in X[~lab,j]))
# leave one run out: choose the best single threshold on 11 runs, predict the 12th; null by permutation (200)
def loo(l):
    ok=0
    for i in range(12):
        m=np.arange(12)!=i; best=(-1,)
        for j in range(X.shape[1]):
            v=np.sort(X[m,j]); 
            for c in (v[:-1]+v[1:])/2:
                a=((X[m,j]>c)==l[m]).sum(); s_=a if a>=5.5 else 11-a
                if s_>best[0]: best=(s_,j,c,a>=5.5)
        ok+=((X[i,best[1]]>best[2])==best[3])==l[i]
    return ok
rng=np.random.default_rng(0); o=loo(lab); nul=[loo(rng.permutation(lab)) for _ in range(150)]; print('leave-one-run-out best threshold: %d of 12, permutation p=%.2f (mean %.1f)'%(o,np.mean(np.array(nul)>=o),np.mean(nul)))
# state at 3.2, 3.5, 3.7 s: long axis error as predictor
for t in (100,130,160,175,185,195,205):
    for k in ('block err rot z','L wrist pos z','block in L pos z','block err pos z'):
        x=np.array([F_[r][k][t-3:t+4].mean() for r in RUN]); print('%.2f %s AUC %.2f |'%(t/50,k,auc(x)),' '.join('%.0f'%v for v in x[lab]),'||',' '.join('%.0f'%v for v in x[~lab]))
