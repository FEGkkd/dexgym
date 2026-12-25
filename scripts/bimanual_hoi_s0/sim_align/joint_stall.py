"""joint_stall.py: do finger joints and wrists stand still when told to move slowly, robot against exam."""
# do the finger joints and wrists of the robot stand still when they are told to move slowly?  speed over 0.1 s, command against reading
import sys,glob; from common import *
def v(x): o=np.full_like(x,np.nan); o[2:-3]=(x[5:]-x[:-5])/.1; return o
B=((3,8),(8,15),(15,30),(30,60),(60,120))
def table(c,q,lag):   # degrees, lag controls
    vc=v(np.r_[np.repeat(c[:1],lag,0),c[:-lag]]); vq=v(q); o=[]
    for a,b in B:
        u=(np.abs(vc)>=a)&(np.abs(vc)<b)&np.isfinite(vq); u[:60]=False; u[690:]=False; r=(vq*np.sign(vc))[u]; w=np.abs(vc)[u]; o.append((np.sum(r<.25*w),u.sum(),np.sum(r),np.sum(w)))
    return np.array(o,float)
def euler(w): return np.degrees(np.concatenate([np.cumsum(np.r_[np.zeros((1,3)),(Rot.from_quat(w[:-1,s*7+3:s*7+7]).inv()*Rot.from_quat(w[1:,s*7+3:s*7+7])).as_rotvec()],0) for s in (0,1)],1))
print('share of time standing still (moving slower than a quarter of the command), and speed over command speed; command speed deg/s',B)
for p in ('fc_46000','k6_20000','k8_22000','v_42000'):
    R=[robot(r) for r in RUNS[p]]; X=[s for s in sims(p) if s['kept']][:12]; P=sorted(glob.glob(str(DATA/f'exam/{p}/main_{p}__*/path.npy')))[:12]
    f=lambda L:'  '.join('%3.0f%% %.2f'%(100*x[0]/x[1],x[2]/x[3]) for x in np.sum(L,0))
    print(p,'fingers robot',f([table(np.degrees(x['cmd']),np.degrees(x['q']),2) for x in R])); print('         fingers exam ',f([table(np.degrees(s['cmd']),np.degrees(np.r_[s['q'][:1],s['q'][:-1]]),3) for s in X]))
    print('         wrists robot ',f([table(euler(x['wcmd']),euler(x['wrist'].reshape(len(x['wrist']),-1)),6) for x in R])); print('         wrists exam  ',f([table(euler(z[:,1:15]),euler(z[:,15:29]),6) for z in (np.load(g) for g in P) if len(z)>=N]))
