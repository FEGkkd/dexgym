# distance of every finger of the robot to the block, from the recorded encoder angles, wrist poses and block pose: thumb plus opposite finger of one hand does not depend on the arm calibration
import numpy as np,json,os,sys,mujoco as mj
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0,'/home/ubuntu/dexgym/tools/pose_policy'); import pose_core as C
O='/home/ubuntu/.local/state/dex-sim2real/pose_runs/'; run=sys.argv[1]; d=O+run+'/'; meta=json.load(open(d+'meta.json')); cal=json.load(open(f'/home/ubuntu/hoi_ws/calibrations/d435_robot/profiles/{meta["calibration"]}/calibration.json')); X=np.array(cal['T_simworld_camera'])
m=mj.MjModel.from_xml_path('/home/ubuntu/dexgym/tools/s0_sim2sim_lab_20261218/lab.xml'); D=mj.MjData(m); N=[mj.mj_id2name(m,1 and mj.mjtObj.mjOBJ_JOINT,i) for i in range(m.njnt)]
adr=[m.jnt_qposadr[N.index(x)] for x in [f'Joint{k+1}_L' for k in range(7)]+[f'Joint{k+1}_R' for k in range(7)]+[x for x in N if x.startswith('l_')]+[x for x in N if x.startswith('r_')]]
G=[(g,mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,g)) for g in range(m.ngeom)]; G=[(g,n) for g,n in G if n and n[:8] in ('l_finger','r_finger') and m.geom_contype[g]]
J=np.load(d+'joints.npy'); st=np.load(d+'stamps.npy'); n=int((np.load(d+'info.npy')[:,0]>0).sum()); po=np.load(d+'poses.npy'); po=po[po[:,0]!=0]; HS=np.array([49.95,49.95,99.87])/2e3
def box(p):   # signed distance of points to the block and the face they are nearest to
    q=np.abs(p)-HS; o=np.linalg.norm(np.maximum(q,0),axis=1); return np.where(o>0,o,q.max(1)),q.argmax(1)*2+(np.take_along_axis(p,q.argmax(1)[:,None],1)[:,0]>0)
rng=np.random.default_rng(0); P={}
for g,nm in G:   # points on the surface of the geom
    t=m.geom_type[g]
    if t==mj.mjtGeom.mjGEOM_MESH: k=m.geom_dataid[g]; P[g]=m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k]+m.mesh_vertnum[k]]
    else:
        u=rng.normal(size=(1500,3)); u/=np.linalg.norm(u,axis=1)[:,None]; r,l=m.geom_size[g][:2]; P[g]=u*r+np.c_[np.zeros((1500,2)),np.sign(u[:,2])*l*(rng.uniform(size=1500)**.3 if t==mj.mjtGeom.mjGEOM_CAPSULE else 1)]
def row_of(arm,hand,B):
    D.qpos[adr]=np.r_[arm,hand]; mj.mj_kinematics(m,D); Bi=np.linalg.inv(B); row={}
    for g,nm in G:
        w=P[g]@D.geom_xmat[g].reshape(3,3).T+D.geom_xpos[g]; q=w@Bi[:3,:3].T+Bi[:3,3]; s,f=box(q); j=int(s.argmin()); c=nm[0]+'TFMRL'[int(nm[8])-1]
        if c not in row or s[j]*1e3<row[c][0]: row[c]=(1e3*s[j],int(f[j]),q[j]*1e3)
    return row
T=range(16,104,8); F5=dict(T=0,F=1,M=2,R=3,L=4); PAIR=dict(l=('T','RM'),r=('T','FM')); base={}; der={}
for k in T:
    if k>=n: break
    t=st[k,0]; t=t if t<1e12 else t-meta['t0']; B=X@C.mat(po[int(np.argmin(abs(po[:,0]-t))),2:9]); r0=row_of(J[k,:14],J[k,14:],B)
    for h in 'lr':
        th=r0[h+'T']; opp=[f for f in PAIR[h][1] if r0[h+f][1]==(th[1]^1)]
        if not opp: continue
        f=min(opp,key=lambda f: r0[h+f][0]); base.setdefault(h,[]).append((r0[h+f][0]+th[0],f))
        for who in ('T',f):
            q=J[k,14:].copy(); o=20*(h=='r')+4*F5[who]; q[[o,o+2,o+3]]+=np.radians(1.); r1=row_of(J[k,:14],q,B); w=r1[h+who]
            der.setdefault(h+who,[]).append(w[0]-r0[h+who][0] if w[1]==r0[h+who][1] else np.nan)
print(run[9:],{h:'gap minus block %.1f mm (quartiles %.1f %.1f) opposite finger %s'%(*np.percentile([x[0] for x in v],[50,25,75]),max(set(x[1] for x in v),key=[x[1] for x in v].count)) for h,v in base.items()},'| mm of gap per degree at all three joints',{k:round(float(np.nanmedian(v)),2) for k,v in der.items()})
