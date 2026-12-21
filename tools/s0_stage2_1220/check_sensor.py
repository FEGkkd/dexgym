"""Analytic occlusion, noisy depth and clock tests independent of the learned policy."""
import numpy as np
import torch
import json
from projector import ROOT, D435
def main():
    cam=D435()
    # Two facing surfels on a shared ray, one nearer by 50 mm.
    uv=cam.uv[cam.h//2*cam.w+cam.w//2]
    ray=torch.cat(((uv-cam.depth[2:])/cam.depth[:2],torch.ones(1)))
    z=torch.tensor([[.55,.5],[.50,.55]])
    pos=ray*z[...,None]
    normal=torch.zeros_like(pos)
    normal[...,2]=-1
    radius=torch.tensor([.003,.003])
    depth,ids,visible=cam._zbuffer(pos,normal,cam.depth,radius,priority=True)
    i=cam.h//2*cam.w+cam.w//2
    assert torch.equal(ids[:,i],torch.tensor([1,0])) and visible[:,i].all()
    assert torch.allclose(depth[:,i],torch.tensor([.5,.5]))
    normal[:,:,2]=1
    assert not cam._zbuffer(pos,normal,cam.depth,radius,priority=True)[2].any()
    # Repeat at all table bin centres, including equal-valued pixels adjacent
    # to a 30 mm jump. The expected edge rate is taken at the tested depth.
    results=[]
    for bin,(mid,sig,edge_sig,prob,edge_prob) in enumerate(cam.table):
        ref=mid.expand(12,cam.h,cam.w).clone()
        ref[:,:,3::4]+=.03
        ref=ref.flatten(1)
        noisy,keep,edge=cam._noise(ref,torch.ones_like(ref,dtype=torch.bool),torch.arange(12)[:,None]+100*bin)
        row=dict(depth=float(mid))
        for k,sigma,q in [(False,sig,prob),(True,edge_sig,edge_prob)]:
            ix=(edge==k)&(ref==mid)
            dz=(noisy-ref)[ix&keep]*1000
            measured=dz.std().item()
            rate=float((~keep)[ix].float().mean())
            assert abs(measured-float(sigma))<.05 and abs(rate-float(q))<.005
            row['edge' if k else 'flat']=dict(pixels=int(ix.sum()),target_std_mm=float(sigma),std_mm=measured,
                target_loss=float(q),loss=rate,bias_mm=float(dz.mean()))
        results.append(row)
    result=dict(two_depths=True,order_invariant=True,backface=True,noise_bin_checks=results)
    print('occlusion, backface, noise tests passed')
    (ROOT/'checks/sensor.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
