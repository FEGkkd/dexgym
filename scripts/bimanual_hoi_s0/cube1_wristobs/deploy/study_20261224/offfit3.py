# where do the hands really stand against the located block? every overlap over 2 mm is impossible, and fingers that carry force in the simulation should touch: fit a constant offset per hand in world axes and in wrist axes
import sys; src=open('/tmp/claude-1000/s/019176107356/scratchpad/ma/touch.py').read(); sys.argv=['x','20261224T130614','7.7,7.8,0.05']
exec(src.split("print('fingers'")[0]); from scipy.optimize import least_squares; from multiprocessing import Pool
RUNS={'20261223T204032':0,'20261224T130614':600,'20261224T130909':600}
allr=sorted(p.name for p in (Path.home()/'.local/state/dex-sim2real/pose_runs').glob('2026122[34]T*'))
z=np.load('/tmp/claude-1000/s/019176107356/scratchpad/ma/simtouch2.npz'); FO=np.median([z[f'f{i}'][:714,:10] for i in range(12)],0); wid=[m.body(n).id for n in ('l_wrist','r_wrist')] if 0 else None
def one(r):
    O=Path.home()/'.local/state/dex-sim2real/pose_runs'/r; meta=json.load(open(O/'meta.json')); J=np.load(O/'joints.npy'); st=np.load(O/'stamps.npy'); n=int((np.load(O/'info.npy')[:,0]>0).sum()); P=np.load(O/'poses.npy'); P=P[P[:,0]!=0]; wr=np.load(O/'wrist.npy'); out=[]
    if n<150: return r,None
    for k in range(10,min(n,714)-3,5):
        t=st[0,0]+(k+1)*2e7; q=np.array([np.interp(t,st[:n,0],J[:n,c]) for c in range(54)]); q[14:]+=Zr; j=min(max(np.searchsorted(P[:,0]+meta['t0'],t),0),len(P)-1); p=P[j,2:]
        if abs(P[j,0]+meta['t0']-t)>4e7 or np.abs(wr[min(k+1,n-1),:,3:7]).sum(1).min()<.5: continue
        R=X[:3,:3]@Rot.from_quat(p[3:7]).as_matrix(); c=X[:3,:3]@p[:3]+X[:3,3]; d.qpos[adr]=q; d.qpos[cq:cq+3]=c; y=np.zeros(4); mj.mju_mat2Quat(y,R.ravel()); d.qpos[cq+3:cq+7]=y; mj.mj_kinematics(m,d); D0=[]; G=[]; PT=[]
        for f,Gm in enumerate(F):
            keep=d.geom_xpos[Gm].copy(); D=lambda s:(d.geom_xpos.__setitem__(Gm,keep+s),1e3*min(mj.mj_geomDistance(m,d,g,h,.1,None) for g in Gm for h in cg))[1]
            D0.append(D(np.zeros(3))); G.append([(D(e)-D(-e))/4 for e in np.eye(3)*.002]); d.geom_xpos[Gm]=keep; ft=np.zeros(6); g=min(Gm,key=lambda g: mj.mj_geomDistance(m,d,g,cg[0],.1,None)); mj.mj_geomDistance(m,d,g,cg[0],.1,ft); PT.append(ft[:3].copy())
        out.append((k,D0,G,[Wr@Rot.from_quat(wr[min(k+1,n-1),s,3:7]).as_matrix() for s in (0,1)],R,PT,(0,c),wr[min(k+1,n-1)].copy()))
    return r,out
if __name__=='__main__':
    with Pool(10) as pool: DATA={r:o for r,o in pool.map(one,allr) if o}
    import pickle; pickle.dump((DATA,FO),open('/tmp/claude-1000/s/019176107356/scratchpad/ma/offfit3.pkl','wb')); print({r:len(o) for r,o in DATA.items()})
