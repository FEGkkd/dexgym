# is it the network or the state? right wrist command (height above its reference, world z; sideways) on identical observations, 1.8-3.0 s, all networks; and the same for the observations of the early robot runs
from lib import *; from q1 import own_filtered
Wm=WR[:3,:3]; f={n:net(n) for n in 's_39000 z_40000 s_41000 u_43000 v_41000 x_41000 g_21000 r_32000 m_28000 s_36000'.split()}
def wr(U,t0):   # filtered action -> right wrist offset in world mm
    g=np.minimum(np.maximum(np.arange(t0,t0+len(U))-9,0),704); return 25*np.array([Wm@R.from_quat(wref[a,1,3:]).apply(u[43:46]) for a,u in zip(g,U)])
print('right wrist command against the reference, world mm (x y z), mean over 1.8-2.4 s and 2.5-3.0 s, same observations'); 
for lab,rs in (('7 runs of 39000',NOON+SUC),('2 runs of x41000',X41)):
    print(lab)
    for n in f:
        a=[];b=[]
        for r in rs:
            X=rec(r)['obs'][60:152]; w=wr(own_filtered(f[n],X,0),60); a.append(w[30:60].mean(0)); b.append(w[65:92].mean(0))
        print('   %-8s'%n,np.mean(a,0).round(1),np.mean(b,0).round(1))
