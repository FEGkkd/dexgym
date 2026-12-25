# which finger joints and which command first separate one run from the others; and the block error component by component around it
import numpy as np,sys
z=np.load("deep46.npz",allow_pickle=True); E,L,J,C,SE,SL=[z[k] for k in ("E","L","J","C","SE","SL")]; F=np.degrees(J[:,:700,14:]); G=np.degrees(C[:,:700,14:])
N=[h+f+str(i) for h in "LR" for f in ("thumb","index","middle","ring","little") for i in range(1,5)]; ang=np.linalg.norm(E[...,3:],axis=-1)
def cmp(bad,good,a,b,step):
    print(f"--- runs {[i+1 for i in bad]} against {[i+1 for i in good]}, {a}-{b} s"); print("  t | block deg xyz bad ; good | mm bad ; good | joints that differ most (actual deg bad-good) | load bad-good")
    for t in np.arange(a,b,step):
        k=slice(int(t*50),int(t*50)+5); d=np.median(F[bad][:,k].mean(1),0)-np.median(F[good][:,k].mean(1),0); s=F[good][:,k].mean(1).std(0)+1.; l=np.median(L[bad][:,k].mean(1),0)-np.median(L[good][:,k].mean(1),0); o=np.argsort(-abs(d))[:5]; q=np.argsort(-abs(l))[:4]
        e=lambda r,i:np.median(E[r][:,k].mean(1),0)[i].round(0).astype(int).tolist()
        print(f"{t:5.2f} | {e(bad,slice(3,6))} ; {e(good,slice(3,6))} | {e(bad,slice(0,3))} ; {e(good,slice(0,3))} | "+" ".join(f"{N[j]} {d[j]:+.0f}({abs(d[j])/s[j]:.0f}s)" for j in o)+" | "+" ".join(f"{N[j]} {l[j]:+.1f}" for j in q))
cmp([3],[0,1,2,4,5],1.4,6.6,.2); cmp([4,5],[0,1,2,3],7.0,9.0,.2)
