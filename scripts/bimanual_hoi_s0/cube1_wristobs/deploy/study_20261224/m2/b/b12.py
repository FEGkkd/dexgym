# does the lag matter later? state at 8.0 s and the end by group, separately for the two second halves
from b3 import *
G={'h1 lag':'163822 164134 164342 172811 173151'.split(),'h1 no lag':'164458 164723'.split(),'s39000 lag':'175227 175429'.split(),'s39000 no lag':'130614 130909 175638'.split()}
F_={r:feat(O[r]) for r in LAG+NO}; K=[k for k in F_[LAG[0]] if k not in('pose held',)]
print('end: error mm / deg over the last 25 controls (own reference, 2 controls late)')
from q4 import err
for g,rs in G.items():
    for r in rs:
        c,ok=blk(O[r]); mm,rv=err(c); a=np.linalg.norm(rv,axis=1); print(g,r,'end %.1f s: %.0f mm %.0f deg'%(len(mm)/50,np.median(mm[-25:]),np.median(a[-25:])),'| rot err 6.5 7 7.5 8 8.4 9 9.3 s',' '.join('%.0f'%a[t-2:t+3].mean() for t in (325,350,375,400,420,450,464)),'| height 8.0 8.4',' '.join('%.0f'%F_[r]['block err pos z'][t-2:t+3].mean() for t in (400,420)))
lab=np.array([r in LAG for r in LAG+NO])
for t in (325,350,400,420):
    X=np.array([[F_[r][k][t-2:t+3].mean() for k in K] for r in LAG+NO]); fl=.7
    P=[np.isin(np.arange(12),c) for c in combinations(range(12),7)]
    def st(l): a,b=X[l],X[~l]; return (a.mean(0)-b.mean(0))/np.sqrt((a.var(0)*7+b.var(0)*5)/10+fl**2)
    s=st(lab); M=np.array([np.abs(st(l)).max() for l in P]); o=np.argsort(-np.abs(s))[:6]; print('%.1f s lag against no lag, %d quantities: largest %.1f, family p=%.3f |'%(t/50,len(K),np.abs(s).max(),(M>=np.abs(s).max()-1e-9).mean()),'; '.join('%s %.1f (%.1f vs %.1f)'%(K[j],s[j],X[lab,j].mean(),X[~lab,j].mean()) for j in o))
