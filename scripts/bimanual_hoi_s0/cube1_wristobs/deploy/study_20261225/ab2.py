import numpy as np
exec(open("ab.py").read().split("def cmpw")[0].replace("print(","(lambda *a:None)("))
z=np.load("deep20.npz",allow_pickle=True)
# block error and finger commands just before the third turn, run by run (deep20 rerun for all eight)
ea=z["ea"].astype(float); print([str(x) for x in z["A"]])
for t in range(440,556,10): print("%5.2f"%(t*.02)," ".join("%s"%("[%3.0f %3.0f %3.0f|%3.0f %3.0f %3.0f]"%(*(1e0*ea[n,t,:3]),*ea[n,t,3:])) for n in range(len(ea))))
x=np.degrees(C[:,:,14:54]); y=np.degrees(J[:,:,14:54]); g=x[:6]; 
print("first time a finger command leaves the range of the six good runs by more than 3 deg (per run)")
for n in (6,7):
    lo,hi=np.minimum.reduce([np.roll(g,s,1).min(0) for s in (-3,0,3)]),np.maximum.reduce([np.roll(g,s,1).max(0) for s in (-3,0,3)]); o=np.maximum(x[n]-hi,lo-x[n]); T=[(int(np.argmax(o[250:,k]>3))+250,k) for k in range(40) if (o[250:,k]>3).any()]; T.sort(); print(R[n],[("%.2f"%(t*.02),N[k],round(float(o[t:t+10,k].max()),1)) for t,k in T[:14]])
    lo,hi=y[:6].min(0),y[:6].max(0); o=np.maximum(y[n]-hi,lo-y[n]); T=[(int(np.argmax(o[250:,k]>3))+250,k) for k in range(40) if (o[250:,k]>3).any()]; T.sort(); print("  readings",[("%.2f"%(t*.02),N[k],round(float(o[t:t+10,k].max()),1)) for t,k in T[:14]])
