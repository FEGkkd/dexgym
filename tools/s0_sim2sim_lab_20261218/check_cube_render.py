"""Run with MUJOCO_GL=egl on a headless workstation. Uses only the offline lab.xml."""
from pathlib import Path
import numpy as np
import mujoco as mj
from PIL import Image
ROOT=Path(__file__).resolve().parent
def check():
    m=mj.MjModel.from_xml_path(str(ROOT/'lab.xml'))
    d=mj.MjData(m)
    mj.mj_resetDataKeyframe(m,d,m.key('lab_ready').id)
    mj.mj_forward(m,d)
    g=m.geom('cube1_collision')
    G=d.geom_xmat[g.id].reshape(3,3)
    # These temporary changes isolate the surface for a neutral-light RGB test.
    m.geom_group[:]=0
    m.geom_group[g.id]=1
    m.vis.headlight.active=1
    m.vis.headlight.ambient[:]=1
    m.vis.headlight.diffuse[:]=0
    m.vis.headlight.specular[:]=0
    m.light_active[:]=0
    opt=mj.MjvOption()
    opt.geomgroup[:]=[0,1,0,0,0,0]
    opt.sitegroup[:]=0
    colors=np.array([[255,38,38],[38,204,38],[38,76,255],[255,230,26],[255,64,217],[26,230,242]])
    w=512
    samples=[]
    with mj.Renderer(m,w,w,max_geom=2500) as ren:
        for i in range(6):
            axis=i//2
            n=G[:,axis]*(1-2*(i%2))
            up=G[:,2 if axis!=2 else 1]
            ren.update_scene(d,camera='manipulation',scene_option=opt)
            for c in ren.scene.camera:
                c.pos[:]=d.geom_xpos[g.id]+n*(.22+g.size[axis])
                c.forward[:]=-n
                c.up[:]=up
                c.frustum_center=0
                c.frustum_top=c.frustum_near*.0625/.22
                c.frustum_bottom=-c.frustum_top
            a=ren.render()
            h=196 if axis!=2 else 96
            face=a[w//2-h:w//2+h,w//2-96:w//2+96].astype(int)
            errors=np.abs(face-colors[i]).max(axis=-1)
            print(['+X','-X','+Y','-Y','+Z','-Z'][i],face[h,96],np.max(errors),float((errors>2).mean()))
            samples.append(a)
            assert np.max(errors)<=2, 'unexpected color or orientation'
    out=ROOT/'final'
    out.mkdir(exist_ok=True)
    Image.fromarray(np.concatenate([a[48:464,144:368] for a in samples],axis=1)).save(out/'six_faces.png')
if __name__=='__main__':
    check()
