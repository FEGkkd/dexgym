# where the right index finger touches the block between 7.2 and 8.0 s (block frame: +y blue far side, +x red underside, z long, + = right end), all six robot runs and the simulation; and the block's own error then
import numpy as np; z=np.load("gap46.npz",allow_pickle=True); a,b,T,ap,bp=z["a"],z["b"],z["T"],z["ap"],z["bp"]; e=np.load("deep46.npz",allow_pickle=True); E,SE=e["E"],e["SE"]
face=lambda p:("under" if p[0]>24 and p[1]<24 else "edge" if p[0]>21 and p[1]>21 else "side" if p[1]>24 else "%d,%d"%(p[0],p[1]))
for f,n in ((6,"index"),(5,"thumb"),(7,"middle")):
    print("right",n,": face (distance mm) per run; sim share under/edge/side")
    for k in range(355,406,5):
        i=list(T).index(k); s=[face(p) for p in bp[:,i,f]]; print("%.1f"%(k/50),["%s %d"%(face(ap[r,i,f]),a[r,i,f]) for r in range(6)],"|",{q:round(np.mean([x==q for x in s]),2) for q in ("under","edge","side")})
print("block error at t: [x,y,z mm][about x,y,z deg] per run | sim 5,50,95 % of each")
for t in (7.0,7.2,7.4,7.5,7.6,7.7,7.8):
    k=int(round(t*50)); print("%.1f"%t,[E[r,k].round(0).astype(int).tolist() for r in range(6)],"|",[np.percentile(SE[:,k,c],[5,50,95]).round(0).astype(int).tolist() for c in range(6)])
