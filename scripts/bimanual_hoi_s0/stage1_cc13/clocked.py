"""One material path, independently clocked at 50 Hz. Units: source samples and speed ratio."""
from dataclasses import replace
from hashlib import sha256
import numpy as np
from dexgym.tasks.direct.bimanual_hoi_s0.reference import cube1 as cb
from dexgym.tasks.direct.bimanual_hoi_s0.reference.loader import _immutable

# Commands: move to a sample at u or dwell at the current sample for the given ticks.
# The short reversal stays inside a region with good prior static-hold samples.
PROFILES={
 'train':[(0,0,40),(36,.5,0),(36,0,30),(16,-.5,0),(16,0,10),(80,2/3,0),
          (326,.5,0),(326,0,25),(436,2/3,0),(456,1/3,0),(456,0,35),
          (476,.5,0),(696,2/3,0),(696,0,15),(805,.5,0),(805,0,30)],
 'check':[(0,0,25),(24,.5,0),(24,0,45),(12,-1/3,0),(12,0,8),(100,.5,0),
          (370,2/3,0),(370,0,35),(551,.5,0),(551,0,20),(805,2/3,0),(805,0,25)],
 'forward':[(805,.5,0)],
}
class PhaseClock:
 """Separate reset from motion. Call tick(u) once per control interval, even during a hold."""
 def __init__(self,length=806): self.end=length-1;self.reset()
 def reset(self,start=0):
  if not 0<=start<=self.end:raise ValueError('bad start')
  self.s=float(start);self.ticks=0
 def tick(self,u):
  if not np.isfinite(u) or abs(u)>1:raise ValueError('speed outside tested input range')
  prev=self.s;self.s=min(self.end,max(0.,prev+float(u)))
  if abs(round(self.s)-self.s)<1e-8:self.s=float(round(self.s))
  self.ticks+=1
  return prev,self.s-prev
def path(profile):
 c=PhaseClock();rows=[];events=[]
 for goal,u,wait in PROFILES[profile]:
  start=c.s
  if u==0:assert goal==c.s and wait>0; count=wait
  else:
   count=round((goal-c.s)/u)
   assert count>0 and abs(c.s+count*u-goal)<1.e-7 and wait==0
  events.append(dict(tick=c.ticks,source=start,end=goal,u=u,steps=count))
  rows.extend(c.tick(u) for _ in range(count))
  assert abs(goal-c.s)<1e-6
 rows.append((c.s,0.))
 assert c.s==c.end
 a=np.array(rows)
 assert np.allclose(np.diff(a[:,0]),a[:-1,1])
 return a[:,0],a[:,1],events
# Randomized command sequences (teacher02). Each sequence starts at source sample 0 and ends at the last one.
# Moving segments last 0.4-3 s; the rate is drawn from {1/3, 1/2, 2/3, 1} with a +-10% continuous perturbation.
# Holds (rate 0) last 0.4-3 s at the start and end and 0.4-1.5 s mid-motion. Short half/third-speed reversals are
# inserted only inside the source range the fixed profiles reverse in (samples 12-36), then held briefly.
RATES=(1/3,.5,2/3,1.);REVERSIBLE=(12.,36.)
POOL_SEEDS=tuple(range(1000,1040))
HELDOUT={'heldout1':9001,'heldout2':9002,'heldout3':9003}
def random_path(seed,length=806):
 rng=np.random.default_rng(seed);c=PhaseClock(length);rows=[]
 def run(u,n):
  for _ in range(int(n)):
   if u>0 and c.s>=c.end:break
   rows.append(c.tick(u))
 run(0,rng.integers(20,151));reversals=0;planned=False
 while c.s<c.end:
  lo,hi=REVERSIBLE
  if not planned and c.s<hi-2:
   # 60% of sequences stop inside the reversible range (a segment boundary) so a reversal can follow.
   planned=True
   if rng.random()<.6:
    u=min(1.,float(rng.choice(RATES))*(1.+rng.uniform(-.1,.1)))
    target=rng.uniform(max(c.s+2.,lo+6.),hi);run(u,np.ceil((target-c.s)/u))
    u=-float(rng.choice((1/3,.5)));back=rng.uniform(4.,min(20.,c.s-lo))
    run(u,max(1,int(back/-u)));run(0,rng.integers(10,40));reversals+=1;continue
  if lo+4<=c.s<=hi and reversals<2 and rng.random()<.35:
   u=-float(rng.choice((1/3,.5)));back=rng.uniform(4.,min(20.,c.s-lo))
   run(u,max(1,int(back/-u)));run(0,rng.integers(10,40));reversals+=1;continue
  if rng.random()<.15:run(0,rng.integers(20,76));continue
  u=min(1.,float(rng.choice(RATES))*(1.+rng.uniform(-.1,.1)))
  run(u,rng.integers(20,151))
 run(0,rng.integers(20,151))
 a=np.array(rows+[(c.s,0.)])
 s=a[:,0];u=np.r_[np.diff(s),0.]
 assert s[0]==0 and s[-1]==c.end and np.all(np.abs(u)<=1+1e-12)
 return s,u
def _arrays(r,model,s,u):
 """Reference arrays on the phase path s with outgoing signed rate u (velocities = nominal x u)."""
 src=np.arange(r.num_states)
 interp=lambda x:cb._resample(x,src,s)
 speed=lambda x:interp(x)*u.reshape((-1,)+(1,)*(x.ndim-1))
 q=interp(r.q_ref)
 wr=cb._resample_pose(r.wrist_pose_ref,src,s)
 ob=cb._resample_pose(r.object_pose_ref[:,None],src,s)[:,0]
 pts,depth=cb._fk(cb.Layout(model),q,wr,ob)
 idx=np.arange(len(s))
 return dict(q_ref=q,qd_ref=speed(r.qd_ref),wrist_pose_ref=wr,wrist_twist_ref=speed(r.wrist_twist_ref),
         object_pose_ref=ob,object_twist_ref=speed(r.object_twist_ref),hand_points_ref=pts,
         hand_points_human=interp(r.hand_points_human),native_geometry_peak_depth_m=depth,
         timestamps=idx*.02,frame_ids=idx,geometry_valid_mask=(depth<=.002).all(-1))
def incoming(s,starts=(0,)):
 rate=np.r_[0.,np.diff(s)]
 rate[list(starts)]=0.
 return rate
def random_profile(r,a,model,name,seed):
 s,u=random_path(seed)
 arrays=_arrays(r,model,s,u)
 h=sha256((r.sha256+f':clock1:random:{seed}').encode()+np.c_[s,u].astype('<f8').tobytes()).hexdigest()
 out=replace(r,sha256=h,recording=r.recording+'@'+name,command_rate=_immutable(incoming(s)),
             **{k:_immutable(x) for k,x in arrays.items()})
 return out,dict(a,reference_sha256=h,source_reference_sha256=r.sha256,frame_count=len(s),profile=name,seed=seed,
                 clock_hz=50,duration_s=out.duration_s)
def pool(r,a,model,seeds=POOL_SEEDS):
 """Concatenate independent random sequences; each frame records its segment's last frame."""
 paths=[random_path(k) for k in seeds]
 s=np.concatenate([p[0] for p in paths]);u=np.concatenate([p[1] for p in paths])
 lengths=[len(p[0]) for p in paths];stops=np.cumsum(lengths);starts=stops-lengths
 end=np.repeat(stops-1,lengths)
 # Each sequence is resampled on its own (quaternion signs continuous within it, as in a single profile).
 parts=[_arrays(r,model,*p) for p in paths]
 arrays={k:np.concatenate([x[k] for x in parts]) for k in parts[0]}
 idx=np.arange(len(s));arrays['timestamps']=idx*.02;arrays['frame_ids']=idx
 for k in ('qd_ref','object_twist_ref','wrist_twist_ref'):assert np.all(arrays[k][u==0]==0),k
 for k in ('q_ref','object_pose_ref','wrist_pose_ref'):
  x=arrays[k]
  assert np.allclose(x[starts],getattr(r,k)[0],atol=1e-6) and np.allclose(x[end[starts]],getattr(r,k)[-1],atol=1e-6)
 h=sha256((r.sha256+':clock1:pool:'+','.join(map(str,seeds))).encode()+np.c_[s,u].astype('<f8').tobytes()).hexdigest()
 out=replace(r,sha256=h,recording=r.recording+'@pool',command_rate=_immutable(incoming(s,starts)),
             segment_end=_immutable(end),**{k:_immutable(x) for k,x in arrays.items()})
 audit=dict(a,reference_sha256=h,source_reference_sha256=r.sha256,frame_count=len(s),profile='pool',
            seeds=list(seeds),segment_starts=starts.tolist(),segment_lengths=lengths,clock_hz=50,
            rate_histogram={str(k):int(v) for k,v in zip(*np.unique(np.round(u,2),return_counts=True))},
            max_reference_depth_mm=(arrays['native_geometry_peak_depth_m'].max(axis=0)*1e3).tolist())
 return out,audit
def build(r,a,model,profile):
 if profile=='pool':return pool(r,a,model)
 if profile in HELDOUT:return random_profile(r,a,model,profile,HELDOUT[profile])
 return scheduled(r,a,model,profile)
def scheduled(r,a,model,profile):
 s,u,events=path(profile)
 src=np.arange(r.num_states);idx=np.arange(len(s))
 interp=lambda x:cb._resample(x,src,s)
 speed=lambda x:interp(x)*u.reshape((-1,)+(1,)*(x.ndim-1))
 q=interp(r.q_ref)
 wr=cb._resample_pose(r.wrist_pose_ref,src,s)
 ob=cb._resample_pose(r.object_pose_ref[:,None],src,s)[:,0]
 pts,depth=cb._fk(cb.Layout(model),q,wr,ob)
 arrays=dict(q_ref=q,qd_ref=speed(r.qd_ref),wrist_pose_ref=wr,wrist_twist_ref=speed(r.wrist_twist_ref),
         object_pose_ref=ob,object_twist_ref=speed(r.object_twist_ref),hand_points_ref=pts,
         hand_points_human=interp(r.hand_points_human),native_geometry_peak_depth_m=depth,
         timestamps=idx*.02,frame_ids=idx,geometry_valid_mask=(depth<=.002).all(-1))
 for key,x in arrays.items():
  assert np.isfinite(x).all(),key
  if key in ('object_twist_ref','wrist_twist_ref','qd_ref'):assert np.all(x[u==0]==0)
  if key in ('q_ref','object_pose_ref','wrist_pose_ref'):
   assert np.allclose(x[0],getattr(r,key)[0],atol=1e-6) and np.allclose(x[-1],getattr(r,key)[-1],atol=1e-6)
   assert np.allclose(np.diff(x,axis=0)[u[:-1]==0],0.,atol=1e-6)
 assert np.allclose(arrays['object_twist_ref'][u<0],speed(r.object_twist_ref)[u<0])
 h=sha256((r.sha256+':clock1:'+profile).encode()+np.c_[s,u].astype('<f8').tobytes()).hexdigest()
 out=replace(r,sha256=h,recording=r.recording+'@'+profile,command_rate=_immutable(incoming(s)),
             **{k:_immutable(x) for k,x in arrays.items()})
 audit=dict(a,reference_sha256=h,source_reference_sha256=r.sha256,frame_count=len(s),
    duration_s=out.duration_s,commands=events,profile=profile,clock_hz=50,
    velocity_rule='nominal world twist and qd at phase times signed outgoing speed',
    max_reference_depth_mm=(depth.max(axis=0)*1e3).tolist())
 return out,audit
