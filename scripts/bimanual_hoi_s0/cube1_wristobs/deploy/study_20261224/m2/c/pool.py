import numpy as np
from scipy.stats import binomtest
z=np.load("J_weak.npz"); m=int(z["m"]); g=z["good"].reshape(-1,m); n=[x.split(" | ") for x in z["names"]]; P=[]
[P.append(x[1]) for x in n if x[1] not in P]
a={p:g[[k for k,x in enumerate(n) if x[1]==p]].ravel() for p in P}
for p in P: print(p,a[p].sum(),"/",a[p].size)
for p,q in (("s39","x41"),("x41","v42"),("x41","v43"),("x41","v40"),("x41","x42")): u,v=a[p],a[q]; b,c=(u&~v).sum(),(~u&v).sum(); print(p,q,"only first",b,"only second",c,"p %.2g"%binomtest(int(b),int(b+c)).pvalue)
