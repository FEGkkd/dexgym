# question 2: robot at 7.4-8.2 s: finger errors against the command, left wrist command; and counterfactual commands of other networks
from lib import *; from q1 import own_filtered,SC,names
Wm=WR[:3,:3]
def wrist_cmd(o,which='cmd'):   # left wrist against its reference: lift (world z, mm), tilt (deg about world... largest rotation component)
    n=len(o['cmd']); g=np.minimum(np.maximum(np.arange(n)-9,0),704); c=o['cmd'][:,:7] if which=='cmd' else o['wrist'][:,0]; r=wref[g,0]
    return 1e3*(c[:,:3]-r[:,:3])@Wm.T, np.degrees((R.from_quat(c[:,3:7])*R.from_quat(r[:,3:]).inv()).as_rotvec())@Wm.T
if __name__=='__main__':
    print('robot: command minus angle (deg) of right thumb0,1 ring0,1 at 7.70-7.80 s | left wrist command: lift mm, rotation world xyz deg at 7.80-7.92 s | real wrist lift 7.9-8.1 | block err 7.5 8.0 8.4')
    for r in NOON+SUC:
        o=rec(r)
        if len(o['cmd'])<430: print(r,'only',len(o['cmd'])); continue
        l=np.degrees(o['cmd'][:,14:]-o['joints'][:,14:]); p,q=wrist_cmd(o); pw,qw=wrist_cmd(o,'wrist'); s=slice(385,391); w=slice(390,397)
        print(r,'load',' '.join('%s %5.1f'%(J[j],l[s,j].mean()) for j in (20,21,22,32,33,34)),'| speed deg/s 7.64-7.82',' '.join('%5.0f'%((np.degrees(o['joints'][391,14+j]-o['joints'][382,14+j]))/.18) for j in (20,21,32,33)),'| cmd',p[w].mean(0).round(1),q[w].mean(0).round(1),'| wrist',pw[395:405].mean(0).round(1),qw[395:405].mean(0).round(1))
    print('\ncounterfactual: left wrist action of each network on the same observations, 7.84 s (own history from 7.0 s, state of the robot): dx dy dz mm (reference wrist axes), rx ry rz deg')
    f={n:net(n) for n in ['s_39000','s_41000','x_41000','v_41000','u_43000','z_40000']}
    for r in NOON+SUC:
        o=rec(r); X=o['obs'][350:400]; print(r)
        for n in f:
            u=own_filtered(f[n],X,0)*SC; a=u[390-350:397-350].mean(0); b=u[365-350:372-350].mean(0); print('   %-8s at 7.8-7.94'%n,np.r_[a[40:43],a[46:49]].round(1),' change since 7.3-7.44',(np.r_[a[40:43],a[46:49]]-np.r_[b[40:43],b[46:49]]).round(1),'norm %.1f mm %.1f deg'%(np.linalg.norm(a[40:43]),np.linalg.norm(a[46:49])))
    print("\nfinger command of each network on the noon observations minus the one of 39000, 7.30-7.80 s, deg; right thumb and ring, then the largest others")
    for lab,rs in (("noon",NOON),("successes",SUC)):
        V={}
        for r in rs:
            X=rec(r)["obs"][340:395]
            for n in f: V.setdefault(n,[]).append(own_filtered(f[n],X,0)[25:50]*SC)
        V={n:np.array(v).mean((0,1)) for n,v in V.items()}; b=V["s_39000"]
        for n in f:
            if n=="s_39000": continue
            d=V[n]-b; o=np.argsort(-abs(d[:40]))[:9]; print("  ",lab,"%-8s"%n," ".join("%s %+.1f"%(J[j],d[j]) for j in (20,21,22,32,33,34)),"| largest"," ".join("%s %+.1f"%(J[j],d[j]) for j in o),"| R wrist mm",d[43:46].round(1),"deg",d[49:52].round(1),"| L wrist mm",d[40:43].round(1),"deg",d[46:49].round(1))
