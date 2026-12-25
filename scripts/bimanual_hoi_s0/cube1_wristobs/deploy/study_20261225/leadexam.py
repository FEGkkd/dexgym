# what the driver's existing velocity lead (off since 2026-11-03) would do to the arm error: same arm model as armexam.py, submitted = command + clip(SEC*lowpass10(command speed), +-CAP deg), kept within 5 deg of the measured joint as in the driver
import numpy as np, glob, sys, os, armexam as A
T=A.T; K=A.K
def err(F,sec,cap):
    R=[np.degrees(np.load(f)[:,:14]) for f in F]; n=np.array([len(a) for a in R]); L=n.max(); C=np.stack([np.vstack([a,np.repeat(a[-1:],L-len(a),0)]) for a in R])
    v=np.zeros_like(C); al=1-np.exp(-2*np.pi*10*T); d=np.diff(C,axis=1,prepend=C[:,:1])/T
    for i in range(1,L): v[:,i]=v[:,i-1]+al*(np.clip(d[:,i],-60,60)-v[:,i-1])
    S=C+np.clip(sec*v,-cap,cap); x=C[:,0].copy(); u=np.zeros_like(x); E=np.zeros((len(R),L,14),np.float32)
    for i in range(L):
        E[:,i]=np.abs(C[:,i]-x); s=S[:,max(i-K,0)]; u+=T*np.clip(3600*(s-x)-144*u,-800,800); x=x+T*u
    for k,m in enumerate(n): E[k,m:]=0
    return E
if __name__=="__main__":
    for g in sys.argv[1:]:
        F=[f for f in sorted(glob.glob(A.B+g.replace("/","/",1)+"__*/arms.npy")) if os.path.getsize(f)>3e5][:32]
        if not F: print(g,"none"); continue
        for sec,cap in ((0,0),(.04,1.),(.05,1.)):
            m=err(F,sec,cap).max(2); print("%-28s n %d lead %.0f ms, at most %.0f deg | largest error: median %.2f max %.2f | hands over 4.9: %3.0f %% | time over 4.5: %.1f %%"%(g,len(F),sec*1e3,cap,np.median(m.max(1)),m.max(),100*(m.max(1)>4.9).mean(),100*(m>4.5).mean()),flush=True)
