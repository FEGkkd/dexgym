# identical recorded observations 7.5-13 s: what x41000 commands differently from s39000 (own filtered history), on the s39000 runs and on the h1 runs
import sys; sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/why"); from lib import *; from q1 import own_filtered
Wm=WR[:3,:3]; f={n:net(n) for n in "s_39000 x_41000".split()}
FAIL=["130614","130909","175227","175429","175638"]; OK="163822 164134 164342 164458 164723 172811 173151".split(); T0=365; T1=650
def wr(U,t0,h):
    g=np.minimum(np.maximum(np.arange(t0,t0+len(U))-9,0),704); return 25*np.array([Wm@R.from_quat(wref[a,h,3:]).apply(u[40+3*h:43+3*h]) for a,u in zip(g,U)])
Z={}
for r in FAIL+OK:
    X=rec(r)["obs"][T0:T1]
    for n in f:
        U=own_filtered(f[n],X,0); Z[r,n]=np.c_[wr(U,T0,0),wr(U,T0,1),15*U[:,46:52],np.degrees(.25)*U[:,:40]]
np.savez("a1.npz",**{f"{r}__{n}":v for (r,n),v in Z.items()})
lab=["Lx","Ly","Lz","Rx","Ry","Rz","Lrx","Lry","Lrz","Rrx","Rry","Rrz"]+J
print("x41000 minus s39000 on the same observations; mean over runs (sd); wrists mm (world) and deg, then largest fingers in deg")
for a in range(375,650,15):
    for lab_,rs in (("s39 flew",FAIL),("h1 flew ",OK)):
        D=[(Z[r,"x_41000"]-Z[r,"s_39000"])[a-T0:a-T0+15] for r in rs]; D=np.array([d.mean(0) for d in D if len(d)==15]); d=D.mean(0); s=D.std(0); o=12+np.argsort(-abs(d[12:]))[:6]
        print("%5.1f %s n%d"%(a/50,lab_,len(D))," ".join("%s%+.1f(%.1f)"%(lab[i],d[i],s[i]) for i in range(6)),"|"," ".join("%s%+.0f"%(lab[i],d[i]) for i in range(6,12)),"|"," ".join("%s%+.0f(%.0f)"%(lab[i],d[i],s[i]) for i in o))
