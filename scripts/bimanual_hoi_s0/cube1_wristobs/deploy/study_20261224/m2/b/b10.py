# first turn (2.0-3.5 s): do v_41000 / v_43000 / z_40000 command like s_39000 (passes on the robot) or like x_41000 (stuck twice)? on the recorded observations of all runs
from b1 import *; from q1 import own_filtered,SC
names='s_39000 x_41000 v_41000 v_43000 v_42000 z_40000 s_41000'.split(); f={n:net(n) for n in names}; Wm=WR[:3,:3]; lab=['Lx','Ly','Lz','Rx','Ry','Rz']+J
def wr(U,t0):
    out=[]
    for i,u in enumerate(U): g=min(max(t0+i-9,0),704); out.append(np.r_[[25*(Wm@R.from_quat(wref[g,h,3:]).apply(u[40+3*h:43+3*h])) for h in range(2)][0],25*(Wm@R.from_quat(wref[g,1,3:]).apply(u[43:46])),np.degrees(.25)*u[:40]])
    return np.array(out)
for a,z,nm in ((100,175,'first turn 2.0-3.5 s'),(175,225,'3.5-4.5 s')):
    D={n:[] for n in names}
    for r in LAG+NO:
        X=O[r]['obs'][a-25:z]
        for n in names: D[n].append(wr(own_filtered(f[n],X,0)[25:],a).mean(0))
    D={n:np.array(v) for n,v in D.items()}; b=D['s_39000']; x=(D['x_41000']-b).mean(0); print(nm,'command minus s_39000 (mean over 12 runs)'); o=np.argsort(-np.abs(x))[:10]; print('           ',' '.join('%8s'%lab[j] for j in o),'| along the x_41000 difference (0 = like s_39000, 1 = like x_41000) | rms wrists mm, fingers deg')
    for n in names[1:]: d=(D[n]-b).mean(0); print(n.ljust(11),' '.join('%8.1f'%d[j] for j in o),'| %.2f'%(d@x/(x@x)),'| %.1f %.1f'%(np.sqrt((d[:6]**2).mean()),np.sqrt((d[6:]**2).mean())))
