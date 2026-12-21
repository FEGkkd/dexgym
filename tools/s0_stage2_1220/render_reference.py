"""Independent triangle rasterization in MuJoCo at native resolution. Software Mesa only."""
from pathlib import Path
import os, json, argparse, time, sys
import numpy as np
import mujoco as mj
import mujoco.egl as egl
from OpenGL import EGL, GL
import simcore as sc
from surfaces import LabScene
HERE=Path(__file__).resolve().parent
CAM=HERE.parent/'s0_d435_1218'
sys.path.insert(0,str(CAM))
import optics
def headless():
    display=EGL.eglGetDisplay(EGL.EGL_DEFAULT_DISPLAY)
    if not EGL.eglInitialize(display,None,None): raise RuntimeError('software EGL unavailable')
    return display
def main(n):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or '50_mesa.json' not in os.environ.get('__EGL_VENDOR_LIBRARY_FILENAMES',''):
        raise RuntimeError('Use cpu.sh only')
    egl.create_initialized_egl_device_display=headless
    z=np.load(HERE/'checks/nominal.npz')
    geo,obj=z['geo'],z['obj']
    cfg=json.loads((CAM/'d435.json').read_text())
    src=sc.scene()[1]
    lab=LabScene(src,HERE.parent/'s0_sim2sim_lab_20261218/lab.xml',cfg['world_from_reference'])
    m=lab.model
    m.vis.quality.offsamples=0
    p=np.array(cfg['placement']['pos']);R=np.array(cfg['placement']['R'])
    pc,Rc=optics.cam_color(p,R,cfg)
    frames=np.rint(np.linspace(0,len(geo)-1,n)).astype(int)
    opt=optics.visible()
    directory=HERE/'checks/ref'
    directory.mkdir(exist_ok=True)
    start=time.monotonic()
    with mj.Renderer(m,480,848,max_geom=2200) as r:
        renderer=GL.glGetString(GL.GL_RENDERER).decode()
        if 'llvmpipe' not in renderer.lower(): raise RuntimeError(renderer)
        print('CPU only:',renderer)
        for i,k in enumerate(frames):
            dest=directory/f'{k:03d}.npz'
            # Always refresh. Do not mix rasters from different calibrations.
            d=lab.set(geo[k],obj[k])
            r.enable_depth_rendering()
            optics.update(r,d,opt,p,R,cfg['depth'])
            dep=r.render().copy()
            r.disable_depth_rendering()
            r.enable_segmentation_rendering()
            optics.update(r,d,opt,p,R,cfg['depth'])
            ids=r.render()
            g=ids[...,0]; match=(ids[...,1]==int(mj.mjtObj.mjOBJ_GEOM))&(g>=0)
            label=np.where(lab.is_box[g],2,np.where(lab.is_extra[g],3,lab.is_hand[g])).astype('uint8')
            label[~match]=0
            r.disable_segmentation_rendering()
            optics.update(r,d,opt,pc,Rc,cfg['color'])
            color=r.render()
            if not np.any(label): raise RuntimeError('empty hand/object raster')
            # Store sparse native pixels, never subsample them for visibility metrics.
            pix=np.flatnonzero(label)
            key=dict(pix=pix.astype('int32'),z=dep.ravel()[pix],label=label.ravel()[pix],k=k)
            if i%10==0 or i==n-1: key['rgb']=color
            np.savez(dest,**key)
            if i%20==0:print(i,k,len(pix),int((label==2).sum()),round(time.monotonic()-start,2))
    (directory/'frames.json').write_text(json.dumps(dict(k=frames.tolist(),renderer=renderer,n=n)))
    print('done',n,round(time.monotonic()-start,2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=200)
    main(p.parse_args().n)
