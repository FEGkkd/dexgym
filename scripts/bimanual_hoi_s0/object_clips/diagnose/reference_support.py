import numpy as np, mujoco
from pathlib import Path
from scipy.optimize import nnls
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference
from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
a,m,r,_=open_reference(Path('artifacts/station_db'),'9cf0f33a/take6_cropped'); L=Layout(m); d=mujoco.MjData(m)
print('R shapes', np.shape(L.hand_side), np.shape(L.hand_region), L.palm_geom_ids, 'ngeom', m.ngeom)
def side(g): 
    b=m.body(m.body_rootid[m.geom_bodyid[g]]).name; return 0 if 'left' in b else 1 if 'right' in b else None
hand=[[g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and side(g)==h] for h in (0,1)]
cube=L.object_geom_id; ft=np.zeros(6)
names=lambda g:(m.body(m.geom_bodyid[g]).name or '?').replace('left_','').replace('right_','').replace('finger','')
W,O,q=(np.array(x) for x in (r.wrist_pose_ref,r.object_pose_ref,r.q_ref))
for f in list(range(0,240,12))+list(range(400,500,12))+list(range(530,851,16)):
    d.qpos[L.finger_qpos]=q[f]; d.qpos[L.wrist_qpos]=W[f][:,[0,1,2,6,3,4,5]]; d.qpos[L.object_qpos]=O[f][[0,1,2,6,3,4,5]]; mujoco.mj_fwdPosition(m,d); out=[]; cols=[]
    for h in (0,1):
        near={}
        for g in hand[h]:
            x=mujoco.mj_geomDistance(m,d,int(g),int(cube),.03,ft)*1000
            if x<29: 
                n=names(g); near[n]=min(near.get(n,99),x)
                if x<3:
                    p=ft[3:]; v=ft[3:]-ft[:3]; v=v/np.linalg.norm(v)*(1 if x>0 else -1)  # into the cube
                    t=np.linalg.svd(v[None])[2][1:]
                    for k in range(8):
                        w=v+.37*(np.cos(k*np.pi/4)*t[0]+np.sin(k*np.pi/4)*t[1]); cols.append(np.r_[w,np.cross(p-O[f,:3],w)/.03])
        out.append(' '.join(f'{k}:{v:.0f}' for k,v in sorted(near.items(),key=lambda z:z[1])[:5]))
    res=nnls(np.array(cols).T,np.r_[0,0,1,0,0,0])[1] if cols else 1.
    print('R',f,int(f*1.5),'unsupported %.2f'%res,'| L',out[0],'| R',out[1])
