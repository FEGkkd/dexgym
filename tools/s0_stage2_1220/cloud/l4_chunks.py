"""Benchmark D435 chunk sizes on the same 768 inputs. No model or weight updates."""
import json,time
import torch,numpy as np
from projector import D435
from l4_common import HERE

@torch.no_grad()
def bench():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    n=768
    with np.load(HERE/'checks/nominal.npz') as f:
        geo=torch.as_tensor(f['geo'],device='cuda')
        obj=torch.as_tensor(f['obj'],device='cuda')
    idx=torch.arange(n,device='cuda')+19
    e=dict(frame=idx,geo_d=geo[idx],obj_d=obj[idx],geo_rgb=geo[idx-2],obj_rgb=obj[idx-2])
    camera=D435().cuda().eval()
    def render():
        return camera.timed(e,np.arange(n)+1000)
    ref=render()
    stats=[]
    for c in [16,32,64,128,256]:
        camera.chunk=c
        pc=render()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        vals=[]
        for _ in range(4):
            t=time.perf_counter()
            pc=render()
            torch.cuda.synchronize()
            vals.append(1000*(time.perf_counter()-t))
        stats.append(dict(chunk=c,ms=float(np.median(vals)),max_abs=float((pc['cloud']-ref['cloud']).abs().max()),
                          valid_equal=torch.equal(pc['available'],ref['available']),
                          peak_GiB=torch.cuda.max_memory_allocated()/2**30))
    print(json.dumps(dict(frames=n,variants=stats),allow_nan=False),flush=True)


if __name__=='__main__':bench()
