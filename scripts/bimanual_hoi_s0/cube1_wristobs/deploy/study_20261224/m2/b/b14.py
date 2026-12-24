# leave one run out: pick the best quantity and threshold on 11 runs, predict the 12th; permutation of the labels gives the chance level
import numpy as np
z=np.load('feat.npz'); A,K,T,lab=z['A'],z['K'],z['T'],z['lab']; rng=np.random.default_rng(1)
def loo(X,l):
    ok=0
    for i in range(12):
        m=np.arange(12)!=i; a,b=X[m][l[m]],X[m][~l[m]]; s=np.abs(a.mean(0)-b.mean(0))/np.sqrt((a.var(0)*len(a)+b.var(0)*len(b))/9+.49); j=s.argmax(); c=(a[:,j].mean()+b[:,j].mean())/2; ok+=((X[i,j]>c)==(a[:,j].mean()>c))==l[i]
    return ok
for a,b in ((10,60),(80,140),(160,175),(180,190),(195,205),(210,215),(220,230),(235,245),(270,270)):
    i=[k for k,t in enumerate(T) if a<=t<=b]; X=A[:,i].reshape(12,-1); o=loo(X,lab); n=np.array([loo(X,rng.permutation(lab)) for _ in range(300)]); print('%.2f-%.2f s: %d quantities, right for %d of 12, chance %.1f, p=%.3f'%(a/50,b/50,X.shape[1],o,n.mean(),np.mean(n>=o)))
