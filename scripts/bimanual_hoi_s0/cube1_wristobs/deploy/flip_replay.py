# flip_replay.py OLD.py NEW.py BUNDLE RUNS_DIR: feed the recorded localizer poses of every robot run through the old and the new block tracking and compare what the policy gets
import sys,importlib.util,numpy as np,glob,os
from scipy.spatial.transform import Rotation as R
def load(p,n): s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
import json
cfg=json.load(open(sys.argv[4]+'/pose_input.json')); old,new=load(sys.argv[1],'old'),load(sys.argv[2],'new'); runs=sys.argv[4]
def feed(M,d):
    import json
    cal=json.load(open(runs+'/cal.json')) if os.path.exists(runs+'/cal.json') else None
    c=M.Core(sys.argv[3],cal=cal,correction=cfg['correction'],max_age_ms=600.).cube; p=np.load(d+'/poses.npy'); info=np.load(d+'/info.npy'); st=np.load(d+'/stamps.npy'); p=p[np.linalg.norm(p[:,5:9],axis=1)>.5]
    t0=10**18; n0=int((p[:,1]<=0).sum()) or 1; out=[]; tick=(st[:,0]-st[0,0]); run=info[:,0]>0
    for i,x in enumerate(p):
        if i==n0: c.restart(True)
        k=np.searchsorted(tick[run],x[1])-1; c.frame_now=int(np.clip(info[run][max(k,0),0]-9,0,len(c.goal)-1)) if i>=n0 else 0
        used=c.pose(t0+int(x[0]),np.r_[x[2:5],x[5:9]],c.frame,t0+int(max(x[1],x[0]))); T=c.last[1] if c.last is not None else np.eye(4)
        G=c.goal[c.frame_now]; out.append((x[0]/1e9,used,c.k,T.copy(),G.copy()))
    return out,dict(c.counts)
for d in sorted(glob.glob(runs+'/2026*')):
    a,ca=feed(old,d); b,cb=feed(new,d); same=all(x[1]==y[1] and np.array_equal(x[3],y[3]) for x,y in zip(a,b)); print(os.path.basename(d),len(a),'identical' if same else 'DIFFERENT',ca,cb)
    if not same:
        for (t,u,k,T,G),(t2,u2,k2,T2,_) in list(zip(a,b))[::1]:
            if 3.0<t<4.6 and int(t*50)%8==0 or .0<t-3.36<.02:
                e=lambda T:(R.from_matrix(G[:3,:3].T@T[:3,:3]).as_rotvec()*57.3).round().astype(int).tolist(); print(f"  {t:.2f} old k{k} {u} {e(T)} | new k{k2} {u2} {e(T2)}")
