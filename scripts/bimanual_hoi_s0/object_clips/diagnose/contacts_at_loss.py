"""Finger contacts of each hand around a loss, for evaluation traces of several policies.
usage: contacts_at_loss.py EVALS CLIP FIRST LAST RUN,RUN START,START   (EVALS/RUN/traces/*.npz)"""
import sys, numpy as np, mujoco
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference
from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.physics.wrist_control import xyzw_to_wxyz
S,CLIP,FIRST,LAST=Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
_,model,ref,_=open_reference(Path('artifacts/station_db'),CLIP); print('P',CLIP,ref.num_states)
lay=Layout(model); d=mujoco.MjData(model); side=np.asarray(lay.hand_side); og=set(lay.object_geom_ids)
def an(q,w,o):
    d.qpos[lay.finger_qpos]=q; d.qpos[lay.wrist_qpos]=xyzw_to_wxyz(w); d.qpos[lay.object_qpos]=xyzw_to_wxyz(o)
    mujoco.mj_kinematics(model,d); mujoco.mj_comPos(model,d); mujoco.mj_collision(model,d); b=[set(),set()]
    for c in d.contact:
        for x,y in ((c.geom1,c.geom2),(c.geom2,c.geom1)):
            if x in og and side[y]>=0 and c.dist<.0005: b[int(side[y])].add(mujoco.mj_id2name(model,1,model.geom_bodyid[y])[2:].replace('_finger','').replace('_tip_sensor_frame','T').replace('_middle','M').replace('_distal','D').replace('_proximal','P').replace('_metacarpal','C'))
    return b
stretch=1.5 if ref.num_states<1000 else 1.
def at(f):
    c=min(int(round(f/stretch)),ref.num_states-1); return np.array(ref.q_ref[c]),np.array(ref.wrist_pose_ref[c]),np.array(ref.object_pose_ref[c])
for a in sys.argv[5].split(','):
    Z={int(np.load(p)['frame_index'][0]):dict(np.load(p)) for p in sorted((S/a/'traces').glob('*.npz'))}
    ends={k:int(z['frame_index'][-1]) for k,z in Z.items()}; print('P',a,'ends',ends)
    cases=[k for k in map(int,sys.argv[6].split(',')) if k in Z]
    for f in range(FIRST,LAST,6):
        q,w,o=at(f); b=an(q,w,o); print('P',a,f,'REF L',sorted(b[0]),'R',sorted(b[1]))
        for k in cases:
            i=np.flatnonzero(Z[k]['frame_index']==f)
            if len(i):
                i=i[-1]; Q,W,O=(Z[k][x][i] for x in ('actual_finger_q','actual_wrist_pose','actual_object_pose')); b=an(Q,W,O)
                rot=np.degrees((R.from_quat(O[3:])*R.from_quat(o[3:]).inv()).magnitude()); we=[np.linalg.norm(W[s,:3]-w[s,:3])*1000 for s in (0,1)]; qe=[np.degrees(np.abs(Q[20*s:20*s+20]-q[20*s:20*s+20]).max()) for s in (0,1)]
                print('P    start',k,'L',sorted(b[0]),'R',sorted(b[1]),f'obj {np.linalg.norm(O[:3]-o[:3])*1000:.0f}mm {rot:.0f}deg wrist {we[0]:.0f}/{we[1]:.0f}mm finger {qe[0]:.0f}/{qe[1]:.0f}deg')
