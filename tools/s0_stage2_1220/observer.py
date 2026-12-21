"""Observation adapters for asynchronous CPU rollouts, batched simulation and replay.

The sensor has no learnable parameters. The caller owns Student and its GRU
state. Only the current XYZRGB cloud crosses the simulator/policy boundary.
"""
import numpy as np
import torch
from timing import OnlineBatch, sample_batch
from projector import LEVELS

def policy_step(student,x,goal,cloud,h=None):
    """Inputs [B,T,667], [B,T,7] (reference), [B,T,P,6]. No current GT."""
    if x.ndim!=3 or x.shape[-1]!=667 or goal.shape!=(*x.shape[:2],7):
        raise ValueError('expected time-aligned proprioception and goal')
    if cloud.ndim!=4 or cloud.shape[:2]!=x.shape[:2] or cloud.shape[-1]!=6:
        raise ValueError('expected current XYZRGB [B,T,P,6]')
    return student(x,None,None,goal,h,cur_override=cloud,aug=False)

def replay_window(sensor,template,level,geo,obj,starts,origins,length,seeds,clocks=None):
    """Single-segment rows [B,L+history,...], no GRU extension or stale targets."""
    if level not in LEVELS:raise ValueError(level)
    if level=='L4':
        if clocks is None or len(clocks)!=len(geo):raise ValueError('clock required for every episode')
        e=sample_batch(geo,obj,clocks,starts,length,origins)
        return sensor.timed(e,seeds)
    b=len(geo)
    starts=np.broadcast_to(np.asarray(starts,dtype=np.int64),(b,))
    offsets=starts-np.broadcast_to(np.asarray(origins,dtype=np.int64),(b,))
    if np.any(offsets<0) or np.any(offsets+length>geo.shape[1]):
        raise IndexError('incomplete window')
    t=torch.arange(length,device=geo.device)[None,:]
    i=torch.arange(b,device=geo.device)[:,None]
    pos=torch.tensor(offsets,device=geo.device)[:,None]+t
    key=(torch.tensor(starts,device=geo.device)[:,None]+t+
         torch.as_tensor(seeds,device=geo.device).long().reshape(-1,1)*1000000)
    values=sensor(geo[i,pos].flatten(0,1),obj[i,pos].flatten(0,1),level,key=key,template=template)
    return {k:v.unflatten(0,(b,length)) for k,v in values.items()}

class Slots:
    """Vectorized ring for arbitrary live slot IDs. Reset before episode reuse.

    Use one object for a worker pool, passing the actual GPU or CPU geometry.
    A camera frame is rendered only on arrival. Proprioception, goals and GRU
    must still advance on every control cycle. No history crosses resets.
    """
    def __init__(self,sensor,template,level,seeds,clocks=None):
        if level not in LEVELS:raise ValueError(level)
        self.sensor,self.template,self.level=sensor,template,level
        self.seeds=np.array(seeds,dtype=np.int64)
        self.times=np.zeros(len(seeds),np.int64)
        self.cached={}
        if level=='L4':
            if clocks is None or len(clocks)!=len(seeds):raise ValueError('need per-slot clocks')
            self.history=OnlineBatch(clocks)

    def reset(self,slot,seed,clock=None):
        if self.level=='L4':
            if clock is None:raise ValueError('missing reset clock')
            self.history.reset(slot,clock)
        self.times[slot]=0
        self.seeds[slot]=seed

    @torch.no_grad()
    def observe(self,geo,obj,slots=None):
        ids=np.arange(len(self.seeds)) if slots is None else np.asarray(slots,dtype=np.int64)
        if (not len(ids) or len(geo)!=len(ids) or len(np.unique(ids))!=len(ids)
                or min(ids)<0 or max(ids)>=len(self.seeds)):
            raise ValueError('each active slot must occur once')
        dev=geo.device
        key=self.seeds[ids]
        if self.level!='L4':
            r=self.sensor(geo,obj,self.level,key=torch.tensor(key*1000000+self.times[ids],device=dev),
                          template=self.template)
        else:
            history=self.history
            active=np.array([not history.clocks[j].repeat[self.times[j]] for j in ids])
            e=history.push(geo,obj,slots=ids)
            if active.any():
                take=torch.tensor(np.flatnonzero(active),device=dev)
                new={k:v.index_select(0,take) for k,v in e.items()}
                frames=self.sensor.timed(new,key[active])
                dest=torch.tensor(ids[active],device=dev)
                for k,y in frames.items():
                    if k not in self.cached:self.cached[k]=y.new_empty((len(self.seeds),*y.shape[1:]))
                    self.cached[k].index_copy_(0,dest,y)
            rows=torch.tensor(ids,device=dev)
            r={k:v.index_select(0,rows) for k,v in self.cached.items()}
        self.times[ids]+=1
        return r
