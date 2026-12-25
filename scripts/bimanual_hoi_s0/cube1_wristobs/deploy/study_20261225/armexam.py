# arm margin exam, second version: the controller's joint commands of the two-arm exam runs through the REAL arm's response (delay 56 ms, w 60, z 1.2, joint acceleration at most 800 deg/s2; fitted on 22 robot runs, armfit4.py).
# armexam.py POLICY...: share of hands in which the error would pass 4.9 deg (the controller stops at 5.0), when, and which joint
import numpy as np, glob, sys, os
B="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"; T=.004; K=14
def err(F):
    A=[np.degrees(np.load(f)[:,:14]) for f in F]; n=np.array([len(a) for a in A]); L=n.max(); C=np.stack([np.vstack([a,np.repeat(a[-1:],L-len(a),0)]) for a in A]); x=C[:,0].copy(); u=np.zeros_like(x); E=np.zeros((len(A),L,14),np.float32)
    for i in range(L): E[:,i]=np.abs(C[:,i]-x); u+=T*np.clip(3600*(C[:,max(i-K,0)]-x)-144*u,-800,800); x=x+T*u
    for k,m in enumerate(n): E[k,m:]=0
    return E,n
if __name__=="__main__":
    for p in sys.argv[1:]:   # POLICY or GROUP/POLICY
        g,q=p.rsplit("/",1) if "/" in p else ("my_mj[swv]_*",p)
        F=[f for f in sorted(glob.glob(B+f"{g}/{q}__*/arms.npy")) if os.path.getsize(f)>1e5]
        if not F: print(p,"none"); continue
        F=F[-128:]; E,n=err(F); m=E.max(2); mx=m.max(1); over=m>4.9; t=[round(float(o.argmax()*T),1) for o in over if o.any()]; j=[("LR"[a//7]+str(a%7+1)) for a in [int(E[k,m[k].argmax()].argmax()) for k in range(len(E)) if over[k].any()]]
        print("%-10s n %3d | hands over 4.9 deg %3d (%2.0f %%) | largest: median %.2f, 90 %% %.2f, max %.2f | mean s over 4.9: %.3f | first at"%(p,len(F),over.any(1).sum(),100*over.any(1).mean(),np.median(mx),np.percentile(mx,90),mx.max(),over.sum(1).mean()*T),{x:t.count(x) for x in sorted(set(t))},"joints",{x:j.count(x) for x in sorted(set(j))},flush=True)
