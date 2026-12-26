# pooled effect of the schedules in n4+n8 (paired, same draws) and separately per condition; and "one hand shift helps in one sign, hurts in the other" from n5, n6, n7
import numpy as np; from scipy.stats import binomtest
W='/DATA/dexgym/wristobs/tmp/m2/b/'
for key in ('x41 from 3.3','x41 from 3.5','x41 from 3.7','v41 3.5'):
    A=[0]*8; N=0
    for f in ('n4','n8'):
        z=np.load(W+f+'.npz'); rec,gd,m=z['rec'],z['good'],int(z['m']); nm=[str(x) for x in z['names']]
        for i,n in enumerate(nm):
            c,s=[x.strip() for x in n.split('|')]
            if not s.startswith(key): continue
            j=[k for k,x in enumerate(nm) if x.split('|')[0].strip()==c][0]; assert 'h1' in nm[j]
            def q(k): r=rec[k*m:k*m+m]; al=r[:,:,-1]>0; return ~al[:,55]|(r[:,55,2]<-35),gd[k*m:k*m+m].astype(bool),~al[:,45]
            (l0,g0,a0),(l1,g1,a1)=q(j),q(i); N+=m
            for t,v in enumerate((l0.sum(),l1.sum(),(l1&~l0).sum(),(l0&~l1).sum(),g0.sum(),g1.sum(),(g1&~g0).sum(),(g0&~g1).sum())): A[t]+=int(v)
    print('%-14s n %d | lag or lost at 5.5 s: h1 %d -> %d (new %d, removed %d, p=%.1g) | full success h1 %d -> %d (+%d -%d, p=%.2g)'%(key,N,*A[:4],binomtest(A[2],A[2]+A[3]).pvalue,*A[4:8],binomtest(A[6],A[6]+A[7]).pvalue))
# does a lag at 5.5 s matter for the end in simulation (h1 groups only)?
for f in ('n4','n5','n6','n8'):
    z=np.load(W+f+'.npz'); rec,gd,m=z['rec'],z['good'],int(z['m'])
    for i,n in enumerate(z['names']):
        n=str(n)
        if ('h1' in n and 'hands' not in n) or 'shift +0 +0' in n or 'shift 0 0' in n:
            r=rec[i*m:i*m+m]; al=r[:,55,-1]>0; l=al&(r[:,55,2]<-35); k=al&~l; g=gd[i*m:i*m+m].astype(bool); print('%s %-36s ends ok: lag %d of %d, no lag %d of %d'%(f,n,g[l].sum(),l.sum(),g[k].sum(),k.sum()))
