# is the picture time stamp right against the joint time stamp? impossible overlap of fingers and block if the block is taken tau ms later (plus) or earlier than its stamp says
import sys; exec(open('/tmp/claude-1000/s/019176107356/scratchpad/ma/offfit.py').read().split("if __name__")[0]); from scipy.spatial.transform import Slerp
INST=[Wr@off[0],Wr@off[1]]
def tau(a):
    r,ta=a; O=Path.home()/'.local/state/dex-sim2real/pose_runs'/r; meta=json.load(open(O/'meta.json')); J=np.load(O/'joints.npy'); st=np.load(O/'stamps.npy'); n=int((np.load(O/'info.npy')[:,0]>0).sum()); P=np.load(O/'poses.npy'); P=P[P[:,0]!=0]; T=P[:,0]+meta['t0']; u=np.r_[True,np.diff(T)>0]; T,P=T[u],P[u]; sl=Slerp((T-T[0])/1e9,Rot.from_quat(P[:,5:9])); o=[]
    if n<150: return r,ta,None
    for k in range(10,min(n,600 if r.startswith('20261224') else 200)-3,4):
        t=st[0,0]+(k+1)*2e7; q=np.array([np.interp(t,st[:n,0],J[:n,c]) for c in range(54)]); q[14:]+=Zr; tb=t+ta*1e6
        if not T[0]<tb<T[-1] or np.abs(T-tb).min()>4e7: continue
        R=X[:3,:3]@sl((tb-T[0])/1e9).as_matrix(); c=X[:3,:3]@np.array([np.interp(tb,T,P[:,2+i]) for i in range(3)])+X[:3,3]; d.qpos[adr]=q; d.qpos[cq:cq+3]=c; y=np.zeros(4); mj.mju_mat2Quat(y,R.ravel()); d.qpos[cq+3:cq+7]=y; mj.mj_kinematics(m,d); D0=[]
        for f,Gm in enumerate(F):
            keep=d.geom_xpos[Gm].copy(); d.geom_xpos[Gm]=keep+INST[f//5]; D0.append(1e3*min(mj.mj_geomDistance(m,d,g,h,.1,None) for g in Gm for h in cg)); d.geom_xpos[Gm]=keep
        o.append((k,D0))
    return r,ta,o
if __name__=='__main__':
    TA=[-60,-40,-30,-20,-10,0,10,20,30,40,60]
    with Pool(14) as pool: Q=pool.map(tau,[(r,t) for r in allr for t in TA],chunksize=2)
    print('tau ms: excess overlap mm (beyond 2) x100 / carrying fingers > 3 mm away %, six old runs 0-4 s | two new runs 0-7 s | 7-12 s')
    for t in TA:
        s=[]
        for sel in (lambda r,k:r<'20261224',lambda r,k:r>'20261224' and k<350,lambda r,k:r>'20261224' and k>=350):
            x=[(k,v) for r,ta,o in Q if ta==t and o for k,v in o if sel(r,k)]; D=np.array([v for _,v in x]); f=np.array([FO[min(k+1,713)] for k,_ in x])>.5; s.append('%5.1f / %3.0f'%(100*np.maximum(0,-D-2).mean(),100*(D[f]>3).mean()))
        print('%4d'%t,'   |  '.join(s))
