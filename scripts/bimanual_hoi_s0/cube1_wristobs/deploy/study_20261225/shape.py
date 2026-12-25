# what an acceleration limit on the SENT joint command would do to the real arm's error (open loop on the exam's commands): largest error and how far the shaped command is from the present one
import numpy as np, glob, os, sys; import armexam as A; T=.004
def shape(C,amax,vmax=48.6):
    y=C[:,0].copy(); v=np.zeros_like(y); Y=np.empty_like(C)
    for i in range(C.shape[1]):
        d=C[:,i]-y; want=np.sign(d)*np.minimum(np.abs(d)/T,np.minimum(np.sqrt(2*amax*np.abs(d)),vmax)); v+=np.clip(want-v,-amax*T,amax*T); y=y+v*T; Y[:,i]=y
    return Y
def real(C):
    x=C[:,0].copy(); u=np.zeros_like(x); E=np.zeros(C.shape,np.float32)
    for i in range(C.shape[1]): E[:,i]=np.abs(C[:,i]-x); u+=T*np.clip(3600*(C[:,max(i-14,0)]-x)-144*u,-800,800); x=x+T*u
    return E
for p in sys.argv[1:]:
    F=[f for f in sorted(glob.glob(A.B+f"my_mj*_*/{p}__*/arms.npy")) if os.path.getsize(f)>3e5][:48]; L=min(np.load(f,mmap_mode="r").shape[0] for f in F); C=np.stack([np.degrees(np.load(f)[:L,:14]) for f in F]).astype(float)
    for a in (None,1000,700,500,400):
        Y=C if a is None else shape(C,a); m=real(Y).max((1,2)); d=np.abs(Y-C); print("%-9s"%p,"limit %-5s"%a,"| error over 4.9: %3.0f %%, median %.2f, max %.2f"%(100*(m>4.9).mean(),np.median(m),m.max()),"| shaped against present command: 99 %% %.1f deg, max %.1f"%(np.percentile(d,99),d.max()),flush=True)
