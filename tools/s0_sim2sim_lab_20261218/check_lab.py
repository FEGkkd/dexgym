"""Offline model checks. Uses no policy, optimizer or hardware."""
from pathlib import Path
import os,json,hashlib
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from fit_view import estimate
root=Path(__file__).resolve().parent
os.chdir(root)
cfg=json.loads(Path('lab.json').read_text())
r=mj.MjModel.from_xml_string(next(Path('original').glob('*.xml')).read_text())
lab=mj.MjModel.from_xml_path('lab.xml')
robot=mj.MjModel.from_xml_path('lab_robot.xml')
assert r.nq==robot.nq==54 and r.nu==lab.nu==robot.nu==54 and lab.nq==61 and lab.nv==60
assert r.opt.timestep==robot.opt.timestep==lab.opt.timestep==.002
assert lab.joint("cube1_free").qposadr[0]==54
# No other dynamic objects. Check the entire original actuation and kinematics, not just dimensions.
for m in [robot,lab]:
    for field in ['jnt_type','jnt_range','jnt_axis','jnt_pos','jnt_qposadr','jnt_dofadr','dof_damping','dof_armature','dof_frictionloss',
                  'body_mass','body_inertia','body_pos','body_quat','body_ipos','body_iquat','body_parentid',
                  'actuator_trnid','actuator_gainprm','actuator_biasprm','actuator_ctrlrange','actuator_forcerange','actuator_gear']:
        a=getattr(r,field);b=getattr(m,field)[:len(a)]
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-12,err_msg=field)
    for kind,n in [('joint',r.njnt),('body',r.nbody),('actuator',r.nu)]:
        for i in range(n):assert getattr(r,kind)(i).name==getattr(m,kind)(i).name
    for i in range(r.nkey):
        np.testing.assert_array_equal(r.key(i).qpos,m.key(r.key(i).name).qpos[:54])
        np.testing.assert_array_equal(r.key(i).ctrl,m.key(r.key(i).name).ctrl)
    nrig=0
    for i in range(r.ngeom):
        g=r.geom(i)
        if not (g.contype[0] or g.conaffinity[0]):continue
        assert g.name
        ref=m.geom(g.name)
        for k in ['bodyid','type','contype','conaffinity','condim','friction','solref','solimp','size','pos','quat']:
            if g.name=='floor' and k=='size':
                assert g.type[0]==ref.type[0]==mj.mjtGeom.mjGEOM_PLANE  # plane size only defines drawing extent
                continue
            np.testing.assert_allclose(getattr(g,k),getattr(ref,k),rtol=0,atol=1e-11,err_msg=g.name+' '+k)
        nrig+=1
desk=cfg['desk'];H=desk['height']
assert np.isclose(lab.geom('lab_table').pos[2]+lab.geom('lab_table').size[2],H)
assert lab.geom('lab_table').contype[0] and lab.geom('lab_table').conaffinity[0]
# Check no separate static tabletop object remaining over the desk footprint (including invisible collision geoms).
d=mj.MjData(lab);mj.mj_resetDataKeyframe(lab,d,lab.key('lab_ready').id);mj.mj_forward(lab,d)
def bounds(g):
    rot=d.geom_xmat[g.id].reshape(3,3)
    a=lab.geom_aabb[g.id]
    c=d.geom_xpos[g.id]+rot@a[:3];w=np.abs(rot)@a[3:]
    return c-w,c+w
def tabletop():
    deskxy=np.array(desk['center_xy'])
    dims=np.array([desk['width'],desk['depth']])/2
    hits=[]
    for i in range(lab.ngeom):
        g=lab.geom(i)
        if g.bodyid[0]!=0 or g.name in ('lab_table','floor'):continue
        a,b=bounds(g)
        if (b[:2]>deskxy-dims).all() and (a[:2]<deskxy+dims).all() and b[2]>H+.00001 and a[2]<H+.17:
            hits.append(g.name)
    return hits
assert not tabletop(),tabletop()
names=[lab.geom(i).name for i in range(lab.ngeom)]
assert not any(x.startswith(('cart_', 'screen', 'cabinet','console','poster_','board_','vr_', 'tripod','rear_bench','pliers','power_strip','estop','locker','platform','stage_end')) for x in names)
for suffix in ['_metal_nail', '_nail_screw']:
    parts=[lab.geom(name) for name in names if name.endswith(suffix)]
    assert len(parts)==10 and all(g.contype[0]==0 and g.conaffinity[0]==0 and lab.body(g.bodyid[0]).name.endswith('_distal') for g in parts)
cube=lab.body('cube1')
assert abs(cube.mass[0]-.06973)<1e-12
np.testing.assert_allclose(cube.ipos,[0,0,0],atol=1e-12)
# Check the entire cubemap in MuJoCo's local +/-X, +/-Y, +/-Z order.
assert not any(n.startswith('blocktag') for n in names)
block=lab.geom('cube1_collision')
assert np.flatnonzero(lab.geom_bodyid==cube.id).tolist()==[block.id]
np.testing.assert_array_equal(block.size,[.025,.025,.05])
np.testing.assert_array_equal(block.quat,[1,0,0,0])
np.testing.assert_array_equal(block.friction,[.6,.005,.0001])
mat=lab.material('cube1_six')
assert block.matid[0]==mat.id
tex=lab.texture('tex_cube1_six')
assert tex.id in lab.mat_texid[mat.id] and tex.type[0]==mj.mjtTexture.mjTEXTURE_CUBE
palette=np.array([[255,38,38],[38,204,38],[38,76,255],[255,230,26],[255,64,217],[26,230,242]])
side=int(tex.width[0])
assert tex.height[0]==6*side and tex.nchannel[0]==3
begin=int(tex.adr[0])
faces=lab.tex_data[begin:begin+18*side**2].reshape(6,side,side,3)
np.testing.assert_array_equal(faces,np.broadcast_to(palette[:,None,None,:],faces.shape))
allq=np.load('saved_qpos.npz')
q=np.vstack([allq['initial_qpos'],allq['qpos']])
assert q.shape==(935,61) and np.isfinite(q).all()
nt=0;mincube=10.
tableid=lab.geom('lab_table').id; blockid=lab.geom('cube1_collision').id
robot_static=[i for i in range(lab.ngeom) if not lab.geom_bodyid[i] and lab.geom_contype[i] and lab.geom(i).name!='floor']
static=set(robot_static)
for pose in q:
    d.qpos[:]=pose;mj.mj_forward(lab,d)
    nt+=sum(bool(set(c.geom)&static) for c in d.contact)
    mincube=min(mincube,bounds(lab.geom('cube1_collision'))[0][2]-H)
assert nt==0,nt
# Independent short drop with fixed robot configuration. Validate the table contact and the free body.
mj.mj_resetDataKeyframe(lab,d,lab.key('lab_ready').id)
fixed=d.qpos[:54].copy()
d.qpos[56]+=.08
touched=False
for _ in range(500):
    d.qpos[:54]=fixed; d.qvel[:54]=0.
    mj.mj_step(lab,d)
    touched|=any(set(c.geom)=={tableid,blockid} for c in d.contact)
assert touched and np.isfinite(d.qpos).all() and abs(d.qpos[56]-H-.025)<.001,d.qpos[-7:]
rest=float(d.qpos[56])
# Spot check other locations to rule out hidden residual props or contact on the former board.
for x,y in [(.22,-.635),(-.625,-.455),(.682,-.52)]:
    mj.mj_resetDataKeyframe(lab,d,lab.key('lab_ready').id)
    d.qpos[54:57]=[x,y,H+.02503]; mj.mj_forward(lab,d)
    assert not any(blockid in c.geom for c in d.contact)
result=dict(version=mj.__version__,cube_local_rgb8=dict(zip(['+X','-X','+Y','-Y','+Z','-Z'],palette.tolist())),nq=lab.nq,nv=lab.nv,nu=lab.nu,ncam=lab.ncam,original_colliders=nrig,
            unchanged_arm_hand=True,table_top=H,static_tabletop_props=[],replayed_kinematic_samples=len(q),new_environment_contacts=nt,
            min_block_table_clearance_m=float(mincube),drop_contact=bool(touched),rest_center_height_m=rest,
            camera_fit_frame_0=estimate()[0],hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in map(Path,['lab_robot.xml','lab.xml','surfaces/cube1_six.png','saved_qpos.npz'])})
print(json.dumps(result,indent=2))
Path('checks.json').write_text(json.dumps(result,indent=2)+'\n')
