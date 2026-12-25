"""arm_delay.py: the same for the arms."""
import sys,glob; from common import *
Ts=np.arange(0,.2,.0025)
def cost(c,w,shift,s):   # wrist s: command and measured pose (n,7), measured at t_k+shift
    n=len(c); t=np.arange(n)*.02; k=slice(60,690); E=[];G=[]
    Rc=Rot.from_quat(c[:,7*s+3:7*s+7]); sl=Slerp(t,Rc); Rm=Rot.from_quat(w[:,7*s+3:7*s+7])[k]
    for T in Ts:
        x=np.clip(t[k]+shift-T-.01,0,t[-1]); r=w[k,7*s:7*s+3]-np.stack([np.interp(x,t,c[:,7*s+i]) for i in range(3)],1); r=r-r.mean(0); E.append((r**2).sum()); d=(sl(x).inv()*Rm).as_rotvec(); G.append(((d-d.mean(0))**2).sum())
    return np.array([E,G])
for p in ('fc_46000','v_42000','k6_20000','k8_22000'):
    A=[];B=[]
    for r in RUNS[p]: x=robot(r); A.append([cost(x['wcmd'],x['wrist'].reshape(len(x['wrist']),-1),-.005,s) for s in (0,1)])
    for f in sorted(glob.glob(str(DATA/f'exam/{p}/main_{p}__*/path.npy')))[:10]:
        P=np.load(f)
        if len(P)<N: continue
        B.append([cost(P[:,1:15],P[:,15:29],0.,s) for s in (0,1)])
    f=lambda X:(1000*Ts[np.sum(X,0).argmin(-1)]).tolist()
    print(p,'[place, turn] delay ms, left and right: robot',f(A),'exam',f(B))
