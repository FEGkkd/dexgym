# where along the block (mm from its centre, + = right end) each finger that touches is, robot against simulation; and the depth of touch
import numpy as np; z=np.load("gap46.npz"); a,b,ap,bp,T=[z[k] for k in ("a","b","ap","bp","T")]; n="Lth Lin Lmi Lri Lli Rth Rin Rmi Rri Rli".split(); print("finger | time s: robot z (n runs touching <4 mm) / sim z")
out=[]
for j in range(10):
    r=[]
    for i,k in enumerate(T):
        A=a[:,i,j]<4; B=b[:,i,j]<4
        if A.sum()>=4 and B.mean()>.6:
            zr,zs=np.median(ap[A,i,j,2]),np.median(bp[B,i,j,2])
            if abs(zr)<47 and abs(zs)<47: r.append((k/50,round(zr),round(zs)))
    d=[x[1]-x[2] for x in r]; print(n[j],"median robot-sim %s mm over %d times"%(np.round(np.median(d),1) if d else None,len(d)),r[::max(1,len(r)//7)])
# wrists relative to the block: robot minus sim, right and left, in block axes
for f,l in ((slice(0,5),"left"),(slice(5,10),"right")):
    d=np.median(a[:,:,f],0)-np.median(b[:,:,f],0); print(l,"distance robot minus sim per finger, median over 1.2-8.6 s",np.median(d,0).round(1).tolist())
