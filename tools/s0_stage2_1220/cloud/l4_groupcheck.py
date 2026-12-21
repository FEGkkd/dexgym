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
    from l4_common import load_r8
    from observer import policy_step
    m,_=load_r8('cuda')
    with np.load(HERE/'checks/nominal.npz') as f:
        x,goal=[torch.as_tensor(f[k],device='cuda')[idx].reshape(32,24,-1) for k in ('x','goal')]
    def forward(pc):
        return policy_step(m,x,goal,pc['cloud'].reshape(32,24,1024,6))[0]
    base=forward(ref)
    stats=[]
    for c in [1,2,3,4,5,7,8,11,12,13,14,15,16,32,64]:
        camera.chunk=c
        pc=render()
        acts=(forward(pc)-base).abs()
        diff=(ref['cloud']-pc['cloud']).abs()
        bad=(diff.amax(-1)>1e-5)
        v=(ref['available']-pc['available']).abs()
        row=dict(chunk=c,max_abs=float(diff.max()),changed_frames=int(bad.any(-1).sum()),
                 changed_points=int(bad.sum()),available_max=int(v.max()),available_neq=int((v!=0).sum()),
                 act_max=float(acts.max()),act_mean=float(acts.mean()))
        print('chunk',c,row['changed_frames'],row['changed_points'],row['available_neq'],row['act_max'],flush=True)
        stats.append(row)
    print(json.dumps(dict(frames=n,variants=stats),allow_nan=False),flush=True)


if __name__=='__main__':bench()
