# simulated late losses of s39000: when, and block error before; is it the loss seen on the robot?
import sys; sys.path.insert(0,"."); from a7 import *
for f in sys.argv[1:]:
    G,A,N=load([f]); z=np.load(f)["z"][...,0].astype(float); late,early=out(G,A); print(f)
    for i,l in enumerate(("s39","h1","x41")):
        m=late[i]; h=np.histogram(np.where(A[i][m]<0,14.3,A[i][m]),[9.5,10,10.5,11,11.5,12,12.5,13,13.5,14.2,14.4])[0]; e=z[i][m]
        print("  %-4s late losses %3d, time of loss 9.5..14 per 0.5 s:"%(l,m.sum()),h.tolist(),"| median deg off at 9 10 10.5 11 11.5 12 12.5 s:"," ".join("%.0f"%np.nanmedian(e[:,int(t*10)]) for t in (9,10,10.5,11,11.5,12,12.5)) if m.any() else "", "| x41 worst in first turn >50 deg and later ok: %d"%((np.nanmax(z[2][:,10:58],1)>50)&G[2]).sum() if i==2 else "")
