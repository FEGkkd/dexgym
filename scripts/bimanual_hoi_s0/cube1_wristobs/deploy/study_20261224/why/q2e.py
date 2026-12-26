# seconds 5.8 to 11: are commands different because of the network or the state? each network on the noon observations and on the successes, wrists in world mm, windows
from lib import *; from q1 import own_filtered
Wm=WR[:3,:3]; f={n:net(n) for n in "s_39000 s_41000 z_40000 u_43000 v_41000 x_41000".split()}
def wr(U,t0,h):
    g=np.minimum(np.maximum(np.arange(t0,t0+len(U))-9,0),704); return 25*np.array([Wm@R.from_quat(wref[a,h,3:]).apply(u[40+3*h:43+3*h]) for a,u in zip(g,U)])
for lab,rs in (("noon (39000 flew)",NOON),("successes (x41000 flew)",SUC)):
    Z={}
    for r in rs:
        X=rec(r)["obs"][280:560]
        for n in f:
            U=own_filtered(f[n],X,0); Z.setdefault(n,[]).append(np.r_["1",wr(U,280,0),wr(U,280,1),np.degrees(.25)*U[:,:40]])
    Z={n:np.mean(v,0) for n,v in Z.items()}; print(lab,": difference to 39000 on identical observations: L wrist xyz mm | R wrist xyz mm | rms fingers deg | three largest fingers")
    for a,b in ((300,340),(340,380),(380,400),(400,430),(430,470),(470,510),(510,555)):
        print("  %.1f-%.1f s"%(a/50,b/50)); 
        for n in f:
            if n=="s_39000": continue
            d=(Z[n]-Z["s_39000"])[a-280:b-280].mean(0); o=np.argsort(-abs(d[6:]))[:4]; print("     %-8s"%n,d[:3].round(1),d[3:6].round(1),"%.1f"%np.sqrt((d[6:]**2).mean())," ".join("%s %+.1f"%(J[j],d[6+j]) for j in o))
