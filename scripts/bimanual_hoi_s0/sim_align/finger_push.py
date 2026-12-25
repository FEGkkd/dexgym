"""finger_push.py: total push of every finger (command minus reading), robot against exam runs out/TAG."""
import sys,glob,json; from common import *
np.set_printoptions(precision=2,suppress=True,linewidth=220)
def sims2(p):
    import common; D=common.DATA; o=[]
    for f in sorted(glob.glob(str(D/f"out/{sys.argv[1]}/main_{p}__*/truth.npy"))):
        T=np.load(f); H=np.load(f.replace("truth.npy","hands.npz"))["hands"]; o.append(dict(q=H[:,40:80],cmd=H[:,:40],kept=len(T)>=N))
    return o
# push of a joint = command minus reading (deg), command as sent 35 ms before the reading ~ 2 controls
def push(q,cmd): c=np.r_[cmd[:1],cmd[:-1]]; return np.degrees(c[60:700]-q[60:700]).reshape(-1,10,4)
for p in ('fc_46000','v_42000','k6_20000','k8_22000'):
    R=np.stack([push(x['q'],x['cmd']) for x in (robot(r) for r in RUNS[p])]); X=[]
    for s in sims2(p):
        if s['kept']: q=np.r_[s['q'][:1],s['q'][:-1]]; X.append(push(q,s['cmd']))   # reading before the command, as on the robot
    X=np.stack(X)
    a=lambda P:np.abs(P).sum(-1).mean((0,1)); m=lambda P:np.abs(P.mean(0)).sum(-1).mean(0)   # sum of |push|; the same of the mean over runs (what repeats)
    f=lambda P:np.sqrt((np.diff(P,axis=1)**2).mean((0,1,3)))
    print(p,'sum |push| deg per finger: robot',a(R),'%.1f'%a(R).mean(),'\n     sim',a(X),'%.1f'%a(X).mean(),'\n   repeated part robot',m(R),'%.1f'%m(R).mean(),' sim',m(X[:len(R)]),'%.1f'%m(X[:len(R)]).mean())
    print('   signed mean by joint robot',R.mean((0,1,2)),'sim',X.mean((0,1,2)),'| abs by joint',np.abs(R).mean((0,1,2)),np.abs(X).mean((0,1,2)))
