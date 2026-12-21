"""Simulated sensor only. Geometry is only used to expose RGB and metric depth images."""
import json,os,sys,numpy as np
from pathlib import Path
import mujoco as mj
import mujoco.egl as egl
from OpenGL import EGL, GL
def headless():
    display=EGL.eglGetDisplay(EGL.EGL_DEFAULT_DISPLAY)
    if not EGL.eglInitialize(display,None,None): raise RuntimeError('software EGL unavailable')
    return display
egl.create_initialized_egl_device_display=headless
HERE=Path(__file__).resolve().parent
T=HERE.parents[1]
sys.path[:0]=[str(HERE.parent),str(T/'s0_gt12_d435_1218')]
from timing import make_clock
from sensor435 import D435Render
CAL=json.loads((T/'s0_d435_1218/d435.json').read_text())
class Camera:
    def __init__(self,m,W,seed,mode,n):
        assert np.allclose(W,CAL['world_from_reference'],atol=1e-6),W
        self.m=m
        self.data=mj.MjData(m)
        self.clock=make_clock(n,seed,mode)
        assert not self.clock.overrun.any()
        self.sensor=D435Render(m,seed,cal=CAL)
        self.driver=GL.glGetString(GL.GL_RENDERER).decode()
        assert 'llvmpipe' in self.driver.lower()
        self.pc=[];self.frames=[];self.diag=[];self.keyframes=[]
        self.history=[]
    def expose(self,t,k,depth):
        assert t<=20*k+1e-5
        at=max(0,min(t/20,k));lo=int(at);hi=min(k,lo+1)
        vel=np.zeros(self.m.nv)
        mj.mj_differentiatePos(self.m,vel,1.,self.history[lo],self.history[hi])
        self.data.qpos[:]=self.history[lo]
        mj.mj_integratePos(self.m,self.data.qpos,vel,at-lo)
        mj.mj_forward(self.m,self.data)
        return self.sensor.render(self.data,depth).copy()
    def read(self,k,d):
        assert k==len(self.history)
        self.history.append(d.qpos.copy())
        c=self.clock
        if not c.repeat[k]:
            depth=self.expose(c.depth_ms[k],k,True)
            rgb=self.expose(c.rgb_ms[k],k,False)
            cloud,diag=self.sensor.observe(depth,rgb,int(c.frame[k]))
            self.pc.append(cloud.copy());self.diag.append(diag)
            self.keyframes.append(k)
            if len(self.pc)==1 or k%80==0:self.frames.append((k,rgb))
        return self.pc[-1]
    def save(self,d,out):
        self.sensor.close()
        c=self.clock;n=len(self.history)
        arr=np.array(self.pc)
        kk=np.asarray(self.keyframes)
        # Lossless logs are kept next to the Ubuntu experiment.
        np.savez_compressed(out/'camera.npz',pc=arr,idx=kk,raw_k=[i for i,_ in self.frames],rgb=[im for _,im in self.frames])
        np.savez_compressed(out/'motion.npz',q=np.array(self.history+[d.qpos.copy()]),
              k=kk,depth=c.depth_ms[:n],color=c.rgb_ms[:n],arrival=c.arrival_ms[:n],frame=c.frame[:n])
        # Smaller plotting copy only. Sub-mm xyz and 8-bit color; policy read original float32.
        import lzma
        with lzma.open(out/'points.xz','wb',preset=1) as f:
            f.write(np.round(arr[...,:3]*10000).astype('<i2').tobytes())
            f.write(np.round(arr[...,3:]*255).astype('uint8').tobytes())
        return dict(driver=self.driver,unique=len(arr),profile=c.profile,age_med=float(np.median(np.arange(n)*20-c.depth_ms[:n])),
            rgb_age_med=float(np.median(np.arange(n)*20-c.rgb_ms[:n])),min_valid=int(min(i['valid_count'] for i in self.diag)))
