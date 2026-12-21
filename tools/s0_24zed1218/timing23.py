"""Sensor exposure clock in milliseconds; 50 Hz actuator loop."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from dataclasses import replace
import mujoco as mj
import torch
class Clock:
 def __init__(self,seed,profile):
  self.timestamps=np.arange(934)*20.
  self.frame=np.arange(934)
  self.profile=profile
  if profile.startswith('d'):
   self.timestamps-=float(profile[1:])
  elif profile.startswith('hz30') or profile in ('low','mid','high','slow','grab'):
   # Warmed camera with a stationary pre-roll. Latest completed frame wins.
   rng=np.random.default_rng(38015+seed)
   period=1000./(30 if profile=='slow' or profile.startswith('hz30') else 60)
   mode=profile[4:] if profile.startswith('hz30') else profile
   ticks=np.arange(-30,1300)
   capture=ticks*period+rng.uniform(0,period)
   # A host-dependent 3 to 4-frame transport time. Separate processing term.
   if mode.startswith('p'):
    n=float(mode[1:]);work=0.;jitter=0.
   else:
    n={'low':3.,'mid':3.5,'high':4.,'slow':3.5,'grab':3.}[mode]
    work={'low':3.,'mid':8.,'high':14.,'slow':8.,'grab':0.}[mode]
    jitter={'low':.5,'mid':2.,'high':3.,'slow':2.,'grab':0.}[mode]
   pipeline=n*period+work
   arrival=capture+pipeline+rng.uniform(-jitter,jitter,len(ticks))
   assert np.all(np.diff(arrival)>0)
   self.frame=np.searchsorted(arrival,self.timestamps,side='right')-1
   assert np.all(arrival[self.frame]<=self.timestamps)
   self.timestamps=capture[self.frame]
  else:assert profile=='sync'
  self.hist=[]
 def observe(self,e,f,virtual):
  self.hist.append((e.batch.physics.data[0].qpos.copy(),e._state.object_pose[0].numpy().copy()))
  assert f==len(self.hist)-1
  return self.at(e,f,virtual,self.timestamps[f])
 def at(self,e,f,v,t):
  assert t<=20*f+1e-5
  if t>=f*20-1.e-7:return e
  i=max(0,t/20.);l=int(np.floor(i));a=i-l;u=min(f,l+1)
  q0,p0=self.hist[l];q1,p1=self.hist[u]
  d=v.batch.physics.data[0];m=v.batch.physics.model
  d.qpos[:]=q0
  if a:
   vel=np.zeros(m.nv)
   mj.mj_differentiatePos(m,vel,1.,q0,q1)
   mj.mj_integratePos(m,d.qpos,vel,a)
  mj.mj_forward(m,d)
  p=p0.copy()
  if a:
   p[:3]=(1.-a)*p0[:3]+a*p1[:3]
   r=Rot.from_quat(p0[3:])
   p[3:]=(r*Rot.from_rotvec(a*(r.inv()*Rot.from_quat(p1[3:])).as_rotvec())).as_quat()
  v._state=replace(v._state,object_pose=torch.from_numpy(p[None]))
  return v
