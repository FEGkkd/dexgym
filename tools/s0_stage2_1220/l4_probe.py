"""Read-only L4 capacity and parity probe. No optimizer, Warp rollout or model changes."""
import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from l4_common import HERE, mix, plain, load_r8, validate_files, sensor_seed, clock_for
from l4_train import Data
from observer import Slots, policy_step
from projector import D435


@torch.no_grad()
def measure(device,batch,slots,steps):
    if min(batch,slots,steps)<1: raise ValueError('positive batch, slots, steps required')
    if device=='cpu' and (batch>4 or slots>8 or steps>5):
        raise ValueError('CPU mode is a small fixture only')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    sc=validate_files()
    st,_=load_r8(device)
    cam=D435().to(device).eval()
    gpu=device=='cuda'
    def sync():
        if gpu:torch.cuda.synchronize()
    if gpu: torch.cuda.reset_peak_memory_stats()
    with np.load(HERE/'checks/nominal.npz') as z:
        seq={k:z[k] for k in ('x','geo','obj','goal')}
    def tensor(k):return torch.from_numpy(seq[k]).to(device)
    geo,obj,x,goal=[tensor(k) for k in ('geo','obj','x','goal')]
    offset=torch.arange(slots,device=device)%(len(x)-steps)
    jobs=mix([dict(id=i,max_steps=steps) for i in range(slots)],1000,0,stream=7)
    stream=Slots(cam,None,'L4',[sensor_seed(j) for j in jobs],[clock_for(j) for j in jobs])
    h=None
    sensor_ms=[]
    policy_ms=[]
    for i in range(steps):
        ix=offset+i
        sync()
        t=time.perf_counter()
        pc=stream.observe(geo[ix],obj[ix])['cloud']
        sync()
        t1=time.perf_counter()
        actions,h=policy_step(st,x[ix,None],goal[ix,None],pc[:,None],h)
        sync()
        sensor_ms.append((t1-t)*1000)
        policy_ms.append((time.perf_counter()-t1)*1000)
        if not torch.isfinite(actions).all():raise ValueError('invalid actions')
    del stream,h
    online_peak=torch.cuda.max_memory_allocated()/2**30 if gpu else None
    if gpu:torch.cuda.reset_peak_memory_stats()

    # Real historical geometry with NaNs in forbidden columns. No labels are collected.
    L=24
    blocks=(batch+31)//32
    n=32*L
    jobs=mix([dict(id=i,max_steps=n) for i in range(blocks)],1000,0,stream=8)
    dataset=Data(cam,device=device,cache_mib=batch*L*24/1024+2)
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/'jobs.json').write_text(json.dumps(plain(jobs)))
        obs=np.full((n,817),np.nan,np.float32)
        obs[:,sc.KEEP]=seq['x'][:n]
        for j in jobs:
            np.savez(root/f"fixture.{j['id']:05d}.npz",obs=obs,a_t=np.zeros((n,52),np.float32),
                     job=np.full(n,j['id']),k=np.arange(n),warm=np.zeros(n,bool),
                     **{k:seq[k][:n] for k in ('geo','obj','goal')})
        dataset.add_files(root.glob('fixture.*.npz'),0)
    starts=np.arange(batch)*L
    measurements=[]
    sample=None
    for stage in ('cold','cached'):
        sync()
        t=time.perf_counter()
        b,m=dataset.gather(starts,L)
        sync()
        t1=time.perf_counter()
        a,_=policy_step(st,b['x'],b['goal'],b['cloud'])
        sync()
        measurements.append(dict(stage=stage,gather_ms=round((t1-t)*1000,2),
                                 forward_ms=round((time.perf_counter()-t1)*1000,2)))
        if not torch.isfinite(a).all(): raise ValueError('nonfinite forward result')
        if sample is None: sample=a[:1].clone()
        torch.testing.assert_close(a[:1],sample,atol=.001,rtol=0.)
        del b,m,a
    return dict(device=device,batch=batch,window=L,slots=slots,online_steps=steps,
                sensor_ms=sensor_ms,policy_ms=policy_ms,online_peak_GiB=online_peak,
                replay=measurements,unique_exposures=dataset.rendered,cache_hits=dataset.hits,
                replay_peak_GiB=torch.cuda.max_memory_allocated()/2**30 if gpu else None,
                includes_physics=False,backward=False,optimizer_steps=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--slots',type=int,default=3)
    p.add_argument('--steps',type=int,default=3)
    args=p.parse_args()
    if args.steps>=944:p.error('use fewer than 944 steps')
    print(json.dumps(measure(**vars(args))))
