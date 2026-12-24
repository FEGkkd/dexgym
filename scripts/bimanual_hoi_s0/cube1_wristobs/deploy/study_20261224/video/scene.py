# scene.py: panels 2 and 3 seen by the robot camera (its calibrated pose and intrinsics), cut to the same window as panel 4
import numpy as np,mujoco as mj
from scipy.spatial.transform import Rotation as R
V='/DATA/dexgym/wristobs/tmp/video'; P=np.load(V+'/prep.npz'); K,CAM,W=P['K'],P['cam'],P['W']; B=np.load('/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy/new1_h1_41000_low.npz',allow_pickle=True)
mat=lambda p:np.block([[R.from_quat(p[3:7]).as_matrix(),np.asarray(p[:3],float)[:,None]],[np.zeros((1,3)),1]])
class Scene:
    def __init__(s,win,W0=1280,H0=720,hands_only=False):
        s.win=win; m=s.m=mj.MjModel.from_xml_path('/DATA/dexgym/easy3/screen/home/dexgym/tools/s0_sim2sim_lab_20261218/lab.xml'); m.vis.global_.offwidth,m.vis.global_.offheight=W0,H0; m.vis.quality.offsamples=8; s.d=mj.MjData(m); s.r=mj.Renderer(m,H0,W0); s.o=mj.MjvOption(); s.o.geomgroup[:]=[1,1,0,0,1,1]; s.o.sitegroup[:]=0
        j=[m.actuator_trnid[a,0] for a in range(m.nu)]; s.hand=[m.jnt_qposadr[i] for i in j if m.joint(i).name[:2] in('l_','r_')]; s.arm=[m.jnt_qposadr[i] for i in j if m.joint(i).name.startswith('Joint')]; s.wr=[m.body('l_wrist').id,m.body('r_wrist').id]; s.cb=m.body('cube1').id; s.cq=m.jnt_qposadr[m.body_jntadr[s.cb]]
        def under(b,r):
            while b>0:
                if b==r: return True
                b=m.body_parentid[b]
            return False
        s.sub=[np.array([g for g in range(m.ngeom) if under(m.geom_bodyid[g],w)]) for w in s.wr]; hg=set(np.concatenate(s.sub)); arms=[g for g in range(m.ngeom) if m.geom_bodyid[g] and g not in hg and m.geom_bodyid[g]!=s.cb]
        for g in range(m.ngeom):
            if m.geom_bodyid[g]==s.cb: m.geom_rgba[g]=0; m.geom_matid[g]=-1
        if hands_only: s.hide=arms
        else: s.hide=[]
        for g in s.hide: m.geom_rgba[g]=0; m.geom_matid[g]=-1
    def draw(s,arm,q,wrist,cube):
        m,d=s.m,s.d
        if arm is not None: d.qpos[s.arm]=arm
        d.qpos[s.hand]=q; C=W@mat(cube); d.qpos[s.cq:s.cq+3]=C[:3,3]; d.qpos[s.cq+3:s.cq+7]=R.from_matrix(C[:3,:3]).as_quat()[[3,0,1,2]]; mj.mj_kinematics(m,d); mj.mj_comPos(m,d); mj.mj_camlight(m,d); s.gap=[]
        for i,w in enumerate(s.wr):
            G=W@mat(wrist[i]); A=d.xmat[w].reshape(3,3); s.gap.append((1e3*np.linalg.norm(G[:3,3]-d.xpos[w]),np.degrees(R.from_matrix(G[:3,:3]@A.T).magnitude())))
            if True:   # the hands stand where the record says (the test lab shifts each hand on its arm by a few mm)
                X=G[:3,:3]@A.T; p0=d.xpos[w].copy()
                for g in s.sub[i]: d.geom_xpos[g]=X@(d.geom_xpos[g]-p0)+G[:3,3]; d.geom_xmat[g]=(X@d.geom_xmat[g].reshape(3,3)).ravel()
        s.r.update_scene(d,camera=-1,scene_option=s.o); sc=s.r.scene; h=np.array([.024975,.024975,.049935]); X=C
        for f in range(6):
            n=np.zeros(3); n[f//2]=1-2*(f%2); sz=h.copy(); sz[f//2]=.0004; g=sc.geoms[sc.ngeom]; mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_BOX,sz,X[:3,:3]@(n*(h-.0004))+X[:3,3],X[:3,:3].ravel(),np.r_[np.clip(P['colours'][f]*1.7,0,235)/255.,1].astype(np.float32)); sc.ngeom+=1
        x0,y0,cw,ch=s.win; near=.05
        for c in (sc.camera[0],sc.camera[1]):
            c.pos[:]=CAM[:3,3]; c.forward[:]=CAM[:3,2]; c.up[:]=-CAM[:3,1]; l,r=(x0-K[0,2])/K[0,0]*near,(x0+cw-K[0,2])/K[0,0]*near; c.frustum_center=(l+r)/2; c.frustum_width=(r-l)/2; c.frustum_top=(K[1,2]-y0)/K[1,1]*near; c.frustum_bottom=(K[1,2]-y0-ch)/K[1,1]*near; c.frustum_near=near; c.frustum_far=20
        return s.r.render().copy()
