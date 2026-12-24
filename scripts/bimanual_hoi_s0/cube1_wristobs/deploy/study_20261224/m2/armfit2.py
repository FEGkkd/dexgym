"""does a joint speed cap (table of helper C) make the training's free wrists follow the robot's wrists better than the whole-wrist caps? commands of v42 and h1 on the robot, against the robot's own wrists"""
import numpy as np, sys
from scipy.spatial.transform import Rotation as Rot
from multiprocessing import Pool
F='/DATA/dexgym/wristobs/tmp/flip/runs/'; R="20261224T201827 20261224T201943 20261224T202123 20261224T202256 20261224T202530 20261224T202755 20261224T164134 20261224T164723".split()
T=np.load('/DATA/dexgym/wristobs/tmp/m3/c/arm_speed_new1_low.npz'); P=T['speed_per_twist'].astype(float)/float(T['cap_rad_s'])
def ang(a,b): return np.degrees((Rot.from_quat(a.reshape(-1,4))*Rot.from_quat(b.reshape(-1,4)).inv()).magnitude()).reshape(a.shape[:-1])
def follow(c,start,lag,v,om,joint,late,both,k2=0.):
    p=start.copy(); out=[]; prev=np.zeros((2,6))
    for k in range(len(c)):
        out.append(p.copy()); g=c[max(k-late,0)]; f=min(max(k-9,0),len(P)-1); st=np.zeros((2,6)); sc=np.ones(2)
        for s in range(2):
            o=min(1,.02/lag)*(g[s,:3]-p[s,:3]); r=min(1,.02/lag)*(Rot.from_quat(g[s,3:])*Rot.from_quat(p[s,3:]).inv()).as_rotvec()
            o*=min(1,.02*v/max(np.linalg.norm(o),1e-12)); r*=min(1,.02*om/max(np.linalg.norm(r),1e-12)); st[s]=np.r_[o,r]
            if joint: sc[s]=1/max(1,np.abs(P[f,s]@(st[s]/.02)).max()/joint)
        if both: sc[:]=sc.min()
        for s in range(2):
            d=st[s]*sc[s]; p[s,:3]+=d[:3]; p[s,3:]=(Rot.from_rotvec(d[3:])*Rot.from_quat(p[s,3:])).as_quat()
    return np.stack(out)
M={'now: lag 0.10, caps 0.22/0.85':(.1,.22,.85,0,0,0),'no caps, lag 0.10':(.1,9,99,0,0,0)}
for lag in (.06,.08,.10): 
    for late in (0,1,2):
        M[f'joint cap, lag {lag:.2f}, late {late}']=(lag,9,99,1.,late,0)
M['joint cap, lag 0.08, late 1, both arms together']=(.08,9,99,1.,1,1); M['joint cap 0.9, lag 0.08, late 1']=(.08,9,99,.9,1,0)
def one(r):
    c=np.load(F+r+'/cmd.npy')[:714,:14].reshape(-1,2,7).astype(float); m=np.load(F+r+'/wrist.npy')[:714].reshape(-1,2,7).astype(float); o={}
    for n,a in M.items():
        x=follow(c,m[0],*a); e=np.linalg.norm(x[:,:,:3]-m[:,:,:3],axis=-1)*1000; q=ang(x[:,:,3:],m[:,:,3:]); z=lambda v:np.sqrt((v**2).mean()); o[n]=[z(e),np.percentile(e,95),z(q),np.percentile(q,95),z(q[115:200]),z(e[115:200])]
    return o
with Pool(8) as p: A=p.map(one,R)
print('%-50s mm rms, 95%% | deg rms, 95%% | 2.3-4 s: deg, mm'%'')
for n in M: print('%-50s %.1f %.1f | %.1f %.1f | %.1f %.1f'%(n,*np.mean([a[n] for a in A],0)))
