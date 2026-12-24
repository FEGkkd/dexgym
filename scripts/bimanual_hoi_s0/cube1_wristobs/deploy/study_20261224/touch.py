# distance (mm, minus = overlap) of every finger to the block on the robot, from recorded joints (measured zeros and hand offset taken in) and the located block
import numpy as np,json,mujoco as mj,sys; from pathlib import Path; from scipy.spatial.transform import Rotation as Rot
run=sys.argv[1]; a0,a1,st_=[float(x) for x in sys.argv[2].split(',')]; O=Path.home()/'.local/state/dex-sim2real/pose_runs'/run; meta=json.load(open(O/'meta.json')); cal=json.load(open(f'/home/ubuntu/hoi_ws/calibrations/d435_robot/profiles/{meta["calibration"]}/calibration.json')); X=np.array(cal['T_simworld_camera'])
cor=json.load(open(Path.home()/'dexgym/tools/pose_policy/pose_input.json'))['correction']; Zr=np.radians(cor['zero_deg']); off=np.array(cor['hands_mm'])/1000
J=np.load(O/'joints.npy'); st=np.load(O/'stamps.npy'); n=int((np.load(O/'info.npy')[:,0]>0).sum()); P=np.load(O/'poses.npy'); P=P[P[:,0]!=0]; t0=meta['t0']
m=mj.MjModel.from_xml_path('/home/ubuntu/dexgym/tools/s0_sim2sim_lab_20261218/lab.xml'); d=mj.MjData(m); N=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_JOINT,i) for i in range(m.njnt)]; nm=lambda g: mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,g) or ''
adr=np.array([m.jnt_qposadr[N.index(x)] for x in [f'Joint{k+1}_L' for k in range(7)]+[f'Joint{k+1}_R' for k in range(7)]+[x for x in N if x.startswith('l_')]+[x for x in N if x.startswith('r_')]]); cq=m.jnt_qposadr[N.index('cube1_free')]
cb=m.jnt_bodyid[N.index('cube1_free')]; cg=[g for g in range(m.ngeom) if m.geom_bodyid[g]==cb and (m.geom_contype[g] or m.geom_conaffinity[g])]; F=[[g for g in range(m.ngeom) if nm(g).startswith(f'{s}_finger{k}_') and m.geom_contype[g]] for s in 'lr' for k in range(1,6)]
W=np.array(cal['T_simworld_camera']); b=np.load(next((Path.home()/'dexgym/tools/pose_policy/policies').glob('new1_s_39000_low.npz'))); Wr=b['world_from_reference'].astype(float)[:3,:3]
print('fingers',[len(x) for x in F],'block geoms',len(cg),'hand offset in world mm',(Wr@off.T).T.round(4)*1000); D=[]; T=np.arange(a0,a1,st_); C=[]
for w in T:
    t=st[0,0]+w*1e9; q=np.array([np.interp(t,st[:n,0],J[:n,c]) for c in range(54)]); q[14:]+=Zr; d.qpos[adr]=q
    j=np.searchsorted(P[:,0]+t0 if P[0,0]<1e15 else P[:,0],t); j=min(max(j,0),len(P)-1); p=P[j,2:]; R=X[:3,:3]@Rot.from_quat(p[3:7]).as_matrix(); c=X[:3,:3]@p[:3]+X[:3,3]; d.qpos[cq:cq+3]=c; z=np.zeros(4); mj.mju_mat2Quat(z,R.ravel()); d.qpos[cq+3:cq+7]=z; mj.mj_kinematics(m,d)
    row=[]; cp=[]
    for i,G in enumerate(F):
        s=Wr@off[i//5]; best=9e9; at=None; keep=d.geom_xpos[G].copy(); d.geom_xpos[G]=keep+s
        for g in G:
            for h in cg:
                ft=np.zeros(6); x=mj.mj_geomDistance(m,d,g,h,.08,ft)
                if x<best: best=x; at=(R.T@(ft[3:]-c)*1000)
        d.geom_xpos[G]=keep; row.append(best*1000); cp.append(at)
    D.append(row); C.append(cp)
print('time | left thumb index middle ring little | right'); 
for w,r in zip(T,D): print('%.2f '%w,' '.join('%5.0f'%v for v in r[:5]),' | ',' '.join('%5.0f'%v for v in r[5:]))
np.savez('/tmp/claude-1000/s/019176107356/scratchpad/ma/touch_'+run+'.npz',T=T,D=np.array(D),C=np.array(C))
print('left thumb contact point on the block, mm in block axes (third = along)',[(round(w,2),np.round(c[0]).astype(int).tolist()) for w,c in zip(T,C)][::2])
