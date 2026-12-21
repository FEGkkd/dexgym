"""Diagnostic only. Same ray sampling as L1b, without mutual hand / box occlusion."""
import torch
from projector import _pick

def variant(sensor,g,o,level):
    if level!='separate':
        raise ValueError(level)
    p,n=sensor._geometry(g,o)
    box=sensor.idx==54
    radius=torch.where(box,.0035,sensor.radius_mm*.001)
    # An occupied ray can contribute up to one point from each group.
    # Each group still self-occludes. No GT label crosses policy_step.
    layers=[sensor._zbuffer(p,n,sensor.depth,radius.masked_fill(exclude,0.),priority=True)
            for exclude in (box,~box)]
    z,ids,valid=[torch.cat(pair,1) for pair in zip(*layers)]
    ray=((sensor.uv-sensor.depth[2:])/sensor.depth[:2]).repeat(2,1)
    pd=torch.cat((ray*z[...,None],z[...,None]),-1)
    xyz=pd@sensor.r.T+sensor.o
    pc=pd@sensor.dc+sensor.dc_t
    roi=(xyz.abs()<sensor.roi).all(-1)&sensor._inside(sensor._project(pc,sensor.color))&(pc[...,2]>0)
    pool=valid&roi
    rank=sensor.priority.repeat(2).expand(len(g),-1)
    sel=torch.topk(rank.masked_fill(~pool,1e6),sensor.points,dim=1,largest=False).indices
    chosen=ids.gather(1,sel)
    live=pool.gather(1,sel)
    pts=_pick(xyz,sel).masked_fill(~live[...,None],2.)
    col=sensor.rgb0[chosen].masked_fill(~live[...,None],0.)
    return dict(box=box[chosen]&live,extra=sensor.extra[chosen]&live,
                available=pool.sum(1),keep=live,cloud=torch.cat((pts,col),-1))
