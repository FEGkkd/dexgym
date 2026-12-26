# distance of every finger of the robot to the block, from the recorded encoder angles, wrist poses and block pose: thumb plus opposite finger of one hand does not depend on the arm calibration
import numpy as np,json,os,sys,mujoco as mj
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0,'/home/ubuntu/dexgym/tools/pose_policy'); import pose_core as C
O='/home/ubuntu/.local/state/dex-sim2real/pose_runs/'; run=sys.argv[1]; d=O+run+'/'; meta=json.load(open(d+'meta.json')); cal=json.load(open(f'/home/ubuntu/hoi_ws/calibrations/d435_robot/profiles/{meta["calibration"]}/calibration.json')); X=np.array(cal['T_simworld_camera'])
m=mj.MjModel.from_xml_path('/home/ubuntu/dexgym/tools/s0_sim2sim_lab_20261218/lab.xml'); D=mj.MjData(m); N=[mj.mj_id2name(m,1 and mj.mjtObj.mjOBJ_JOINT,i) for i in range(m.njnt)]
adr=[m.jnt_qposadr[N.index(x)] for x in [f'Joint{k+1}_L' for k in range(7)]+[f'Joint{k+1}_R' for k in range(7)]+[x for x in N if x.startswith('l_')]+[x for x in N if x.startswith('r_')]]
G=[(g,mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,g)) for g in range(m.ngeom)]; G=[(g,n) for g,n in G if n and n[:8] in ('l_finger','r_finger') and m.geom_contype[g]]
J=np.load(d+'joints.npy'); st=np.load(d+'stamps.npy'); n=int((np.load(d+'info.npy')[:,0]>0).sum()); po=np.load(d+'poses.npy'); po=po[po[:,0]!=0]; h=np.array([49.95,49.95,99.87])/2e3
def box(p):   # signed distance of points to the block and the face they are nearest to
    q=np.abs(p)-h; o=np.linalg.norm(np.maximum(q,0),axis=1); return np.where(o>0,o,q.max(1)),q.argmax(1)*2+(np.take_along_axis(p,q.argmax(1)[:,None],1)[:,0]>0)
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
T=range(0,241,4); R=[]; 
for k in T:
    if k>=n: break
    t=st[k,0]; t=t if t<1e12 else t-meta['t0']; i=int(np.argmin(abs(po[:,0]-t))); R.append(row_of(J[k,:14],J[k,14:],X@C.mat(po[i,2:9])))
b=C.Bundle('/home/ubuntu/dexgym/tools/pose_policy/policies/new1_g_21000_low.npz'); W=np.asarray(b.d['world_from_reference']); L={}
letter=dict(zip(['20261223T204056','20261223T210247','20261223T221808','20261223T222747','20261223T223725','20261223T225250'],'ABCDEF'))[run]
for tag in ('z+0','z+2','soft_z+0'):
    p='/tmp/claude-1000/s/019176107356/scratchpad/ma/hands/zero1/%s_%s/'%(tag,letter); z=np.load(p+'hands.npz'); a=np.load(p+'arms.npy')[:,-14:]; K=len(z['cube']); L[tag]=[row_of(a[min(int((k+1)*len(a)/K),len(a)-1)],z['hands'][k,40:],W@C.mat(z['cube'][k])) for k in T if k<K]
import pickle; pickle.dump(dict(robot=R,**L),open(f'/tmp/claude-1000/s/019176107356/scratchpad/ma/sq_{run}.pkl','wb'))
