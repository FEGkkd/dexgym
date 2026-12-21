"""D435 optical geometry. R maps optical (+right,+down,+forward) into world."""
import numpy as np, mujoco as mj
def frame(pos,look):
    z=np.subtract(look,pos);z/=np.linalg.norm(z)
    x=np.cross(z,[0.,0.,1.]);x/=np.linalg.norm(x)
    return np.column_stack((x,np.cross(z,x),z))
def params(info):
    k=info['k']
    return k[0],k[4],k[2],k[5],info['width'],info['height']
def project(scene,p,R,info):
    fx,fy,cx,cy,w,h=params(info)
    for c in scene.camera:
        c.pos[:]=p
        c.up[:]=-R[:,1];c.forward[:]=R[:,2]
        n=c.frustum_near
        c.frustum_center=n*((w-1)/2-cx)/fx
        c.frustum_top=n*(cy+.5)/fy
        c.frustum_bottom=c.frustum_top-n*h/fy
def cam_color(p,R,cal):
    Rc=R@np.asarray(cal['ext']['R']).T
    return p-Rc@np.array(cal['ext']['t']),Rc
def update(r,d,opt,p,R,k):
    r.update_scene(d,scene_option=opt,camera='operator')
    for flag in (mj.mjtRndFlag.mjRND_SHADOW,mj.mjtRndFlag.mjRND_REFLECTION):
        r.scene.flags[flag]=0
    project(r.scene,p,R,k)
def visible():
    opt=mj.MjvOption();opt.geomgroup[:]=[1,1,0,0,1,1];opt.sitegroup[:]=0
    return opt
