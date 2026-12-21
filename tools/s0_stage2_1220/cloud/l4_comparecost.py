"""Throughput controls, no optimizer. Baseline switches only the sensor in the L4 harness."""
import argparse
import gc
import json
import time
import numpy as np
import torch
import observer
from l4_common import load_r8, HERE
from l4_rollcheck import probe
from l4_capacity import Nominal
from train import Data as BaseData


def roll(n,steps):
    original=observer.Slots
    class Full:
        def __init__(self,sensor,template,level,seeds,clocks):
            self.times=np.zeros(len(seeds),np.int64)
            self.template=load_r8('cuda')[0].template
        def reset(self,w,seed,clock):
            self.times[w]=0
        def observe(self,geo,obj,slots):
            self.times[slots]+=1
            return dict(cloud=self.template.current(geo,obj),
                        available=torch.full((len(geo),),1024,dtype=torch.long,device=geo.device))
    out=[]
    try:
        for name,kind,length in [('warm',original,14),('full',Full,steps),('L4',original,steps)]:
            observer.Slots=kind
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            print('run',name,flush=True)
            result=probe(n,length,False)
            out.append(result['collector_s'])
    finally:
        observer.Slots=original
    print(json.dumps(dict(worlds=n,steps=steps,full_seconds=out[1],l4_seconds=out[2],l4_over_full=out[2]/out[1],
                          optimizer_steps=0)),flush=True)


def step_cost(B,L,repeats):
    torch.set_num_threads(1)
    torch.manual_seed(1000)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    st,base=load_r8('cuda')
    st.train()
    l4=Nominal(B,L)
    s1=BaseData(device='cuda',store='cpu')
    s1.n=l4.n
    s1.ss=torch.as_tensor(l4.starts)
    s1.se=torch.as_tensor(l4.ends)
    blocks=s1.n//l4.period
    s1.t={key:value.repeat(blocks,*([1]*(value.ndim-1))) for key,value in l4.t.items()}

    def one(tag,seed):
        gen=torch.Generator(device='cuda').manual_seed(seed)
        torch.cuda.synchronize()
        tic=time.perf_counter()
        if tag=='full':
            b,mask=s1.batch(B,L,8,gen)
            act,_=st(b['x'],b['geo'],b['obj'],b['goal'],aug=True,gen=gen)
        else:
            b,mask=l4.batch(B,L,8,gen)
            act,_=observer.policy_step(st,b['x'],b['goal'],b['cloud'])
        loss=((act-b['a_t']).square().mean(-1)*mask).sum()/mask.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(st.parameters(),1.,error_if_nonfinite=True)
        st.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return (time.perf_counter()-tic)*1000
    one('full',1000)
    one('L4',1000)
    stats={'full':[], 'L4':[]}
    for i in range(repeats):
        for tag in (('full','L4') if i%2==0 else ('L4','full')):
            stats[tag].append(one(tag,1000))
    # Alternative minibatch to measure rendering misses after warmup.
    before=l4.rendered
    miss=one('L4',1199)
    assert all(torch.equal(v,base['state'][k]) for k,v in st.state_dict().items())
    print(json.dumps(dict(batch=B,window=L,times_ms=stats,median_ratio=np.median(stats['L4'])/np.median(stats['full']),
                          different_windows_ms=miss,extra_renders=l4.rendered-before,optimizer_steps=0)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['roll','batch'])
    p.add_argument('--batch',type=int,default=416)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--worlds',type=int,default=360)
    p.add_argument('--steps',type=int,default=64)
    a=p.parse_args()
    if a.mode=='roll':roll(a.worlds,a.steps)
    else:step_cost(a.batch,24,a.repeats)
