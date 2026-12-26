# robot against simulated exam robots, same measures 3.0-4.6 s
from b1 import *; import glob
Wm=WR[:3,:3]; S=W+'code/artifacts/cube_new1/sim2sim/'; groups=sys.argv[1:] or ['e_new1_s_39000_x0.7_32','e_new1_s_39000_x1_32']
c=json.load(open(W+'tmp/sink/e_new1_s_39000_x1_32.json')); print({k:v for k,v in c[0].items() if k not in ('zero','hkp','hfric','by_name','spring','hkv')})
def feat(cmdw,w,b,late):
    n=len(w); g=np.minimum(np.maximum(np.arange(n)-9,0),704); d={}
    if late: b=np.r_[np.repeat(b[:1],late,0),b[:-late]]
    e=np.degrees((R.from_quat(oref[g,3:7]).inv()*R.from_quat(b[:,3:])).as_rotvec()); p=1e3*(b[:,:3]-oref[g,:3])@Wm.T
    for k,x in enumerate('xyz'): d['block rot '+x]=e[:,k]
    for k,x in enumerate('xyz'): d['block pos '+x]=p[:,k]
    for h,H in enumerate('LR'):
        r=wref[g,h]
        for k,x in enumerate('xyz'): d[f'{H} cmd {x}']=(1e3*(cmdw[:,h,:3]-r[:,:3])@Wm.T)[:,k]
        for k,x in enumerate('xyz'): d[f'{H} wrist {x}']=(1e3*(w[:,h,:3]-r[:,:3])@Wm.T)[:,k]
        rc=np.degrees((R.from_quat(cmdw[:,h,3:])*R.from_quat(r[:,3:]).inv()).as_rotvec())@Wm.T; rr=np.degrees((R.from_quat(w[:,h,3:])*R.from_quat(r[:,3:]).inv()).as_rotvec())@Wm.T
        for k,x in enumerate('xyz'): d[f'{H} cmd rot {x}']=rc[:,k]; d[f'{H} wrist rot {x}']=rr[:,k]
    return d
ROB={r:feat(np.stack([O[r]['cmd'][:,:7],O[r]['cmd'][:,7:14]],1),O[r]['wrist'],blk(O[r])[0],0) for r in LAG+NO}; SIM=[]
corr=1e-3*np.array([[.0,0,0],[0,0,0]])
for a in groups:
    for d in sorted(glob.glob(S+a+'/*/hands.npz')):
        h=np.load(d); p=np.load(os.path.dirname(d)+'/path.npy') if 'os' in globals() else np.load(d.replace('hands.npz','path.npy')); n=min(len(p),len(h['cube']))
        if n<260: continue
        SIM.append(feat(p[:n,1:15].reshape(-1,2,7),p[:n,15:29].reshape(-1,2,7),h['cube'][:n],2))
T=[150,160,170,180,185,190,195,200,205,210,215,220,230]; print('lag | no lag | simulation median; n sim',len(SIM)); print(' '*14,' '.join('%14.2f'%(t/50) for t in T))
m=lambda D,k,t: np.median([x[k][t-1:t+2].mean() for x in D])
for k in SIM[0]: print(k.ljust(14),' '.join('%4.0f|%4.0f|%4.0f'%(m([ROB[r] for r in LAG],k,t),m([ROB[r] for r in NO],k,t),m(SIM,k,t)) for t in T))
