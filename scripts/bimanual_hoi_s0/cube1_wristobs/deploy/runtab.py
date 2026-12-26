# runtab.py CORE.py BUNDLE RUNS_DIR RUN: block against its reference every 0.5 s from the recorded localizer poses, on the training machine
import sys,importlib.util,json,numpy as np
from scipy.spatial.transform import Rotation as R
s=importlib.util.spec_from_file_location('m',sys.argv[1]); M=importlib.util.module_from_spec(s); sys.modules['m']=M; s.loader.exec_module(M); runs=sys.argv[3]; d=runs+'/'+sys.argv[4]
c=M.Core(sys.argv[2],cal=json.load(open(runs+'/cal.json')),correction=json.load(open(runs+'/pose_input.json'))['correction'],max_age_ms=600.).cube; p=np.load(d+'/poses.npy'); info=np.load(d+'/info.npy'); st=np.load(d+'/stamps.npy'); p=p[np.linalg.norm(p[:,5:9],axis=1)>.5]
t0=10**18; n0=int((p[:,1]<=0).sum()) or 1; run=info[:,0]>0; tick=(st[:,0]-st[0,0])[run]; out=[]
for i,x in enumerate(p):
    if i==n0: c.restart(True)
    k=max(np.searchsorted(tick,x[1])-1,0); c.frame_now=int(np.clip(info[run][k,0]-9,0,len(c.goal)-1)) if i>=n0 else 0
    u=c.pose(t0+int(x[0]),np.r_[x[2:5],x[5:9]],c.frame,t0+int(max(x[1],x[0]))); T,G=c.last[1],c.goal[c.frame_now]; out.append((x[0]/1e9,u,np.linalg.norm(T[:3,3]-G[:3,3])*1000,np.degrees(np.arccos(np.clip((np.trace(T[:3,:3]@G[:3,:3].T)-1)/2,-1,1))),*(R.from_matrix(G[:3,:3].T@T[:3,:3]).as_rotvec()*57.3),*((T[:3,3]-G[:3,3])*1000)))
o=np.array(out,float); print(sys.argv[4],'poses',len(p),dict(c.counts),'last step',int(info[-1,0]),'paused ticks',int(info[run][:,1].sum()),'ticks',int(run.sum())); g=np.diff(p[:,0])/1e6; print('gaps over 60 ms:',[(round(p[i+1,0]/1e9,2),int(g[i])) for i in np.flatnonzero(g>60)])
for t in np.arange(.5,o[-1,0]+.01,.5):
    j=int(np.argmin(abs(o[:,0]-t))); print(f"{t:5.1f} s used {int(o[j,1])} | off {o[j,2]:4.0f} mm {o[j,3]:4.0f} deg | rot about block axes {o[j,4:7].round().astype(int).tolist()} | mm {o[j,7:10].round().astype(int).tolist()}")
