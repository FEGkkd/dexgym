"""D435 observation model. Geometry is a simulator input, never a policy feature.

Build once with prepare_surface.py. All per-frame tensor arithmetic is on the
device of the module. CPU is the default. Use forward in bounded chunks.
Coordinates are in W, meters. Sensor settings are read, not modified.
"""
from pathlib import Path
import json
import torch
import numpy as np
from torch import nn
from torch.nn.functional import max_pool2d

ROOT=Path(__file__).resolve().parent
CAM=ROOT.parent/'s0_d435_1218'
LEVELS=('L0','L1a','L1b','L2','L3','L4')

def _rot(q):
    x,y,z,w=q.unbind(-1)
    return torch.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),
                        1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),
                        1-2*(x*x+y*y)],-1)

def _u(key,pixel,salt):
    # Stateless uint32-style hash. Independent of segmentation, batch and window.
    x=(pixel+key*1000003+salt*123456791)&0xffffffff
    x=((x^(x>>16))*0x7feb352d)&0xffffffff
    x=((x^(x>>15))*0x846ca68b)&0xffffffff
    return (((x^(x>>16))&0xffffff).float()+.5)/16777216.

def _normal(key,pixel,salt):
    return torch.erfinv((_u(key,pixel,salt)*2-1).clamp(-.999999,.999999))*1.41421356237

def _pick(table,index):
    return table.gather(1,index[...,None].expand(-1,-1,table.shape[-1]))

class D435(nn.Module):
    def __init__(self, path=ROOT/'checks/surfaces.npz', stride=4, points=1024, chunk=16,
                 config=CAM/'d435.json', radius_mm=4.6, native=True):
        super().__init__()
        if stride not in (2,4) or chunk<1: raise ValueError('expected 2x or 4x and chunk >= 1')
        self.s=stride; self.h=480//stride; self.w=848//stride
        self.points=points;self.chunk=chunk; self.radius_mm=radius_mm
        def buf(k,v,dtype=torch.float32):
            self.register_buffer(k,torch.as_tensor(v,dtype=dtype))
        with np.load(path,allow_pickle=False) as a:
            for k in ('idx','xyz','normal','rgb0','rgb','extra'):
                buf(k,a[k],torch.int64 if k=='idx' else torch.bool if k=='extra' else torch.float32)
        d=json.loads(Path(config).read_text())
        W=np.asarray(d['world_from_reference'])
        P=d['placement']
        buf('o',(P['pos']-W[:3,3])@W[:3,:3])
        buf('r',W[:3,:3].T@np.array(P['R']))
        buf('dc',np.array(d['ext']['R']).T)
        buf('dc_t',d['ext']['t'])
        buf('roi',d['roi_ref_m'])
        buf('limits',d['z_limits_m'])
        for k in ('color','depth'):
            f=d[k]['k']
            buf(k,[f[0],f[4],f[2],f[5]])
        buf('size',[848.,480.])
        # Directional contributions in W, material and headlight from lab.xml.
        dirs=np.array([[.18,.19,1],[-.62,.15,1],[-.2,-.6,1]])
        buf('dirs',(dirs/np.linalg.norm(dirs,axis=1,keepdims=True)).T)
        buf('lamps',[[.21,.21,.22],[.139,.14,.147],[.087,.084,.081]])
        buf('ambient',[.54,.55,.585]);buf('head',[.13,.13,.14])
        a=np.asarray(d['rgb_global_8bit']);buf('sigma_global',a/255)
        buf('sigma_rgb',np.sqrt(np.maximum(np.array(d['rgb_jitter_8bit'])**2-a*a,0))/255)
        buf('table',[[np.mean(j['range_mm'])*.001,j['jitter_mm'][1],j['edge_jitter_mm'][1],
                      j['hole'],j['edge_hole']] for j in d['noise']])
        v,u=np.mgrid[0:self.h,0:self.w]
        buf('uv',np.stack((u,v),-1).reshape(-1,2)*stride+(stride-1)/2)
        # Low-discrepancy priority within image tiles, with deterministic tie breaks.
        pattern=np.array([[0]])
        while len(pattern)<16:
            pattern=np.block([[4*pattern,4*pattern+2],[4*pattern+3,4*pattern+1]])
        priority=pattern[v%16,u%16]+np.random.default_rng(7).random(v.shape)
        # Use the same highest-priority native pixel in each block as the
        # deployed priority sampler. Depth-buffer rays use that pixel, RGB
        # stays centred. This preserves spatial coverage across reductions.
        self.native=native
        if native:
            yy,xx=np.mgrid[0:480,0:848]
            order=pattern[yy%16,xx%16]+np.random.default_rng(7).random(yy.shape)
            blocks=order.reshape(self.h,stride,self.w,stride).transpose(0,2,1,3)
            blocks=blocks.reshape(-1,stride*stride)
            dv,du=np.divmod(blocks.argmin(1),stride)
            self.uv.copy_(torch.from_numpy(np.stack((u.ravel()*stride+du,v.ravel()*stride+dv),1)))
            priority=blocks.min(1)
        buf('priority',priority.ravel())
        buf('neighbors',[[0,0],[1,0],[0,1],[1,1]],torch.long)

    def _geometry(self,geo,obj):
        G=torch.cat((geo,torch.cat((obj[:,:3],_rot(obj[:,3:])),1)[:,None]),1)
        g=G.index_select(1,self.idx)
        rot=g[...,3:].reshape(len(geo),-1,3,3)
        def mv(v):return (rot*v[None,:,None,:]).sum(-1)
        p=mv(self.xyz)+g[...,:3]
        return (p-self.o)@self.r, mv(self.normal)@self.r

    def _light(self,n,p):
        cosine=(-(n*p).sum(-1)/p.norm(dim=-1).clamp_min(.01)).clamp_min(0)
        light=self.ambient+cosine[...,None]*self.head+((n@self.r.T)@self.dirs).clamp_min(0)@self.lamps
        return (self.rgb*light).clamp(0,1)

    def _project(self,p,intr):
        return p[...,:2]/p[...,2:].clamp_min(.001)*intr[:2]+intr[2:]

    def _inside(self,uv):
        return ((uv>=0)&(uv<self.size)).all(-1)

    def _zbuffer(self,p,n,intr,radius,priority=False):
        # Tangent-disc splat onto four nearby pixel centres. Geometrically
        # bounded footprint prevents an edge-on plane from crossing a finger.
        b,N=p.shape[:2];s=self.s;M=self.w*self.h
        uv=self._project(p,intr)
        ij=torch.floor((uv+.5)/s-.5).long()[:,:,None,:]+self.neighbors
        u,v=ij.unbind(-1)
        flat=(v*self.w+u).clamp(0,M-1)
        if priority and self.native:
            sample=self.uv[flat]
            x=(sample[...,0]-intr[2])/intr[0]
            y=(sample[...,1]-intr[3])/intr[1]
        else:
            x=(u*s+(s-1)*.5-intr[2])/intr[0]
            y=(v*s+(s-1)*.5-intr[3])/intr[1]
        dot=(p*n).sum(-1,keepdim=True)
        nx,ny,nz=n.unbind(-1); a,bp,c=p.unbind(-1)
        den=nx[...,None]*x+ny[...,None]*y+nz[...,None]
        z=dot/den.clamp_max(-1e-5)
        dr2=(x*z-a[...,None]).square()+(y*z-bp[...,None]).square()+(z-c[...,None]).square()
        valid=((u>=0)&(u<self.w)&(v>=0)&(v<self.h)&(den<0)&(dot<0)
               &(z>self.limits[0])&(z<self.limits[1])&(dr2<radius.square()[None,:,None]))
        # Stable lexicographic argmin (micrometre depth, sample id).
        bad=2_000_000*N
        q=z.clamp(0,1.5).mul(1e6).round().long()*N+torch.arange(N,device=p.device)[None,:,None]
        out=torch.full((b,M),bad,dtype=torch.long,device=p.device)
        out.scatter_reduce_(1,flat.flatten(1),q.masked_fill(~valid,bad).flatten(1),'amin')
        return (out//N).float()*1e-6,out%N,out!=bad

    def _noise(self,z,mask,key):
        B=len(z)
        high=z.masked_fill(~mask,0).view(B,1,self.h,self.w)
        low=z.masked_fill(~mask,2).view_as(high)
        edge=((max_pool2d(high,3,1,1)+max_pool2d(-low,3,1,1))>.012).flatten(1)
        i=torch.searchsorted(self.table[:,0].contiguous(),z).clamp(1,len(self.table)-1)
        l=self.table[i-1];h=self.table[i]
        t=((z-l[...,0])/(h[...,0]-l[...,0])).clamp(0.,1.)
        tab=torch.lerp(l,h,t[...,None])
        sig=torch.where(edge,tab[...,2],tab[...,1])
        prob=torch.where(edge,tab[...,4],tab[...,3])
        pix=torch.arange(z.shape[1],device=z.device)
        keep=_u(key,pix,1)>=prob
        z=(z*1000+_normal(key,pix,2)*(sig**2-1/12).clamp_min(0).sqrt()).round()*.001
        return z,keep,edge

    def _observe(self,geo,obj,level,key,rgb_geo,rgb_obj,diag,backface,extras):
        p,n=self._geometry(geo,obj)
        B=len(geo)
        noisy=level in ('L3','L4');lit=level in ('L2','L3','L4')
        radius=torch.where(self.idx==54,.0035,self.radius_mm*.001)
        if level=='L1a':
            # Diagnostic with no inter-surface occlusion; raw, front-facing
            # surface sites are eligible independently, including hidden ones.
            z=p[...,2];valid=(z>self.limits[0])&(z<self.limits[1])
            if backface:valid=valid&((p*n).sum(-1)<0)
            if not extras:valid=valid&~self.extra
            ids=torch.arange(p.shape[1],device=p.device).expand(B,-1)
            uv=self._project(p,self.depth)
            valid=valid&self._inside(uv)
            rank=_u(0,ids,216)
            pd=p
        else:
            z,ids,valid=self._zbuffer(p,n,self.depth,radius,priority=True)
            if noisy:
                z,keep,edge=self._noise(z,valid,key)
                post=valid&keep
            rank=self.priority.expand(B,-1)
            ray=(self.uv-self.depth[2:])/self.depth[:2]
            pd=torch.cat((ray*z[...,None],z[...,None]),-1)
        xyz=pd@self.r.T+self.o
        pc=pd@self.dc+self.dc_t
        color_uv=self._project(pc,self.color)
        roi=(xyz.abs()<self.roi).all(-1)&self._inside(color_uv)&(pc[...,2]>0)
        pool=roi&(post if noisy else valid)
        selected=torch.topk(rank.masked_fill(~pool,1e6),self.points,dim=1,largest=False).indices
        chosen=ids.gather(1,selected)
        points=_pick(xyz,selected)
        live=pool.gather(1,selected)
        # Missing samples are masked and outside the voxel grid. Never fill GT.
        if lit:
            if level=='L4':
                p,n=self._geometry(rgb_geo,rgb_obj)
            q=p@self.dc+self.dc_t; nc=n@self.dc
            _,cid,visible=self._zbuffer(q,nc,self.color,radius*1.2)
            # Only use the old color raster. Never query the true face ID at
            # depth time to impute a missing RGB value.
            rgb=_pick(self._light(n,p),cid)
            color=rgb.masked_fill(~visible[...,None],.40)
            ij=((_pick(color_uv,selected)+.5)/self.s).floor().long()
            index=ij[...,1].clamp(0,self.h-1)*self.w+ij[...,0].clamp(0,self.w-1)
            col=_pick(color,index)
            chan=torch.arange(3,device=p.device)
            col=col+_normal(key,chan,11)[:,None,:]*self.sigma_global
            col=col+_normal(key[...,None],index[...,None]*3+chan,12)*self.sigma_rgb
            # Same 8-bit color representation as the native RGB sensor.
            col=(col.clamp(0,1)*255).round()/255
        else:
            col=self.rgb0[chosen]
        cloud=torch.cat([points.masked_fill(~live[...,None],2.),col.masked_fill(~live[...,None],0.)],-1)
        out=dict(cloud=cloud,keep=live,available=pool.sum(1))
        if diag:
            out.update(box=(self.idx[chosen]==54)&live,extra=self.extra[chosen]&live,
                       z=z,ids=ids,mask=valid,roi=roi,pick=selected)
            if lit:out['color_missing']=~visible.gather(1,index)&live
            if noisy:out.update(edge=edge,holes=~keep&roi&valid)
        return out

    @torch.no_grad()
    def forward(self,geo,obj,level='L1b',*,key=None,rgb_geo=None,rgb_obj=None,template=None,
                diag=False,backface=True,extras=True):
        """B frames; key is per-episode seed * 1_000_000 + camera frame id.
        Return current only. Use the original Student's template.target(goal_t).
        """
        if level not in LEVELS or geo.ndim!=3 or geo.shape[1:]!=(54,12) or obj.shape!=(len(geo),7) or len(geo)==0:
            raise ValueError('invalid level or expected geometry [B,54,12] and objects [B,7]')
        if level=='L0':
            if template is None: raise ValueError('pass the original Stage 1 template')
            pc=template.current(geo,obj)
            return dict(cloud=pc,keep=torch.ones_like(pc[...,0],dtype=torch.bool),
                        available=torch.full_like(pc[:,0,0],pc.shape[1],dtype=torch.long))
        if level in ('L2','L3','L4') and key is None: raise ValueError('need camera noise keys')
        if level=='L4' and (rgb_geo is None or rgb_obj is None):raise ValueError('need RGB exposure geometry')
        if key is not None:key=key.to(geo.device,torch.long).reshape(len(geo),1)
        cut=lambda x,s:None if x is None else x[s]
        result=[]
        for i in range(0,len(geo),self.chunk):
            s=slice(i,i+self.chunk)
            result.append(self._observe(geo[s],obj[s],level,cut(key,s),cut(rgb_geo,s),cut(rgb_obj,s),
                                         diag,backface,extras))
        return {k:torch.cat([r[k] for r in result]) for k in result[0]}

    def timed(self,exposure,seed,diag=False):
        """Accept timing.sample_window/batch or Online{History,Batch}.push outputs."""
        e=exposure
        key=e['frame'].long()
        lead=key.shape
        key=key+torch.as_tensor(seed,device=key.device).long().reshape(-1,*([1]*(max(1,key.ndim)-1)))*1_000_000
        r=self(e['geo_d'].reshape(-1,54,12),e['obj_d'].reshape(-1,7),'L4',key=key,
               rgb_geo=e['geo_rgb'].reshape(-1,54,12),rgb_obj=e['obj_rgb'].reshape(-1,7),diag=diag)
        return {k:x.reshape(lead+x.shape[1:]) for k,x in r.items()}
