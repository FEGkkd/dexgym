# MuJoCo: h1 course (s39000) against the switch to x41000 at 3.5 s, same starts and seeds
from simturn import *; from collections import defaultdict; from scipy.stats import binomtest,fisher_exact
G=defaultdict(dict)
for a,n,h in loadg(['m2b_off_x1','m2b_off_h2_x1','m2b_neg_x1']):
    v,k=n.split('__',1); e=zerr(h['cube']); G[v][k]=(len(e)<=275 or e[275]<-30)
tot=[0,0,0,0,0]
for a,b in (('s39_off66','h2_off66'),('s39_off44mid','h2_off44mid'),('h1_neg','h2_neg')):
    K=sorted(set(G[a])&set(G[b])); x=np.array([G[a][k] for k in K]); y=np.array([G[b][k] for k in K]); c,d=int((y&~x).sum()),int((x&~y).sum()); print(a,b,'pairs',len(K),'lag or lost %d -> %d, new %d removed %d p=%.3g, Fisher p=%.3g'%(x.sum(),y.sum(),c,d,binomtest(c,c+d).pvalue,fisher_exact([[x.sum(),len(K)-x.sum()],[y.sum(),len(K)-y.sum()]])[1]))
    if 'neg' not in a: tot=[t+v for t,v in zip(tot,(len(K),int(x.sum()),int(y.sum()),c,d))]
print('both offsets',tot,'p=%.3g'%binomtest(tot[3],tot[3]+tot[4]).pvalue)
