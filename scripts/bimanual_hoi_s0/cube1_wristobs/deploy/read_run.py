import sys,json,glob,os,numpy as np
sys.path.insert(0,'/home/ubuntu/dexgym/tools/pose_policy'); import pose_core as C
from pathlib import Path
d=Path(sys.argv[1]); L=lambda k:np.load(d/(k+'.npy'),mmap_mode='r'); info=np.array(L('info')); n=int((info[:,0]>0).sum()); print('ticks',n,'steps',info[n-1,0],'paused',int(info[:n,1].sum()))
print('cube age ms p50/95/max',np.percentile(info[:n,2],[50,95,100]).round(0),'held max',info[:n,3].max(),'compute',np.percentile(info[:n,4],[50,99,100]).round(1))
P=np.array(L('poses')); m=int((P[:,0]!=0).sum()); P=P[:m]; g=np.diff(P[:,0])/1e6; print('poses',m,'gap max ms',g.max().round(0),'latency',np.percentile((P[:,1]-P[:,0])/1e6,[50,95,100]).round(0))
R=Path.home()/'hoi_ws/calibrations/d435_robot'; meta=json.loads((d/'meta.json').read_text()); cal=json.loads((R/'profiles'/meta['calibration']/'calibration.json').read_text())
b=C.Bundle('/home/ubuntu/dexgym/tools/pose_policy/policies/new1_b_12000.npz'); G=C.Geometry(b,cal); D=b.d; o=D['object_ref']; w=D['wrist_ref']
W=np.array(L('wrist'))[:n]; J=np.array(L('joints'))[:n]; cmd=np.array(L('cmd'))[:n]; act=np.array(L('action'))[:n]; seen=np.array(L('seen'))[:n]; ref=np.clip(np.arange(n)-9,0,len(w)-1)
ang=lambda A,B:np.degrees(2*np.arccos(np.clip(np.abs((A*B).sum(-1)),0,1)))
for s in range(2):
    e=1e3*np.linalg.norm(W[:,s,:3]-w[ref,s,:3],axis=1); c=1e3*np.linalg.norm(cmd[:,7*s:7*s+3]-w[ref,s,:3],axis=1); f=1e3*np.linalg.norm(cmd[:,7*s:7*s+3]-W[:,s,:3],axis=1)
    print('LR'[s],'every 15 ticks: wrist-ref mm',e[::15].round(0),'\n  wrist-ref deg',ang(W[:,s,3:],w[ref,s,3:])[::15].round(0),'\n  cmd-ref mm',c[::15].round(0),'\n  cmd-wrist mm',f[::15].round(0),'deg',ang(cmd[:,7*s+3:7*s+7],W[:,s,3:])[::15].round(0))
# cube error against the reference
T=[C.mat(x) for x in P[:,2:]]; gc=[C.inv(G.reference_camera)@C.mat(x) for x in o]; sym=C.box_rotations(); t0=0; tick=np.array(L('stamps'))[:n]; tt=(tick[:,0]-meta['t0'])
out=[]
for k in range(0,n,10):
    i=np.searchsorted(P[:,1],tt[k])-1
    if i<0: out.append((k,None)); continue
    H=gc[ref[k]]; X=T[i]; a=min(np.degrees(C.angle(X[:3,:3]@S@H[:3,:3].T)) for S in sym); out.append((k,round(1e3*np.linalg.norm(X[:3,3]-H[:3,3]),0),round(a,0)))
print('cube error (tick, mm, deg)',out)
q=J[:,:14]; dq=np.gradient(q,.02,axis=0); print('arm speed max rad/s per joint',np.abs(dq).max(0).round(2)); print('arm jerkiness: mean |d2q| last 40',np.abs(np.diff(q[-40:],2,axis=0)).mean(0).round(5))
h=J[:,14:]; fc=cmd[:,14:]; print('finger cmd-actual max',np.abs(fc-h).max().round(2)); a=np.abs(act); print('action wrist |a| p50/95/max',np.percentile(a[:,:12],[50,95,100]).round(2),'finger',np.percentile(a[:,12:],[50,95,100]).round(2)); print('action change per tick wrist',np.abs(np.diff(act[:,:12],axis=0)).mean(0).round(2))
