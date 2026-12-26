# identical robot observations 8.0-10.6 s: what the second half (x41000) commands differently from 39000, separately on the 39000 runs and on the successes
from lib import *; from q1 import own_filtered
Wm=WR[:3,:3]; f={n:net(n) for n in "s_39000 x_41000 v_41000 z_40000".split()}
FAIL=['130614','130909','175227','175429','175638']; OK='163822 164134 164342 164458 164723 172811 173151'.split()
def wr(U,t0,h):
    g=np.minimum(np.maximum(np.arange(t0,t0+len(U))-9,0),704); return 25*np.array([Wm@R.from_quat(wref[a,h,3:]).apply(u[40+3*h:43+3*h]) for a,u in zip(g,U)])
for lab,rs in (("39000 flew",FAIL),("joined flew",OK)):
    Z={}
    for r in rs:
        X=rec(r)["obs"][380:465]
        for n in f:
            U=own_filtered(f[n],X,0); Z.setdefault(n,[]).append(np.r_["1",wr(U,380,0),wr(U,380,1),np.degrees(.25)*U[:,:40]])
    print(lab,"runs",len(rs),"| minus 39000 on the same observations: L wrist xyz mm | R wrist xyz mm (sd over runs) | largest fingers deg")
    for a,b in ((400,430),(430,450),(450,465)):
        for n in list(f)[1:]:
            D=np.array([(p-q)[a-380:b-380].mean(0) for p,q in zip(Z[n],Z["s_39000"])]); d=D.mean(0); s=D.std(0); o=np.argsort(-abs(d[6:]))[:6]; print("  %.1f-%.1f %-8s"%(a/50,b/50,n),d[:3].round(1),d[3:6].round(1),"sd",s[:6].round(1)," ".join("%s %+.1f"%(J[j],d[6+j]) for j in o))
