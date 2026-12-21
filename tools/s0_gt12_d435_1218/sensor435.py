"""D435 camera model shared by the offline S0 training and lab replay paths."""
from pathlib import Path
import sys,os,json
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from optics import project,update,visible,params,cam_color
HERE=Path(__file__).resolve().parent
K=HERE.parent/'s0_24zed1218'
sys.path.append(str(K))
from clock24 import Clock24
CAL=json.loads((HERE/'d435.json').read_text())
LAB=HERE.parent/'s0_sim2sim_lab_20261218/lab.xml'

class D435Clock(Clock24):
    """Contiguous replay of measured arrival jitter and missing frames, latest available only."""
    def __init__(self,seed,profile='mix',steps=944):
        rng=np.random.default_rng(seed+1435)
        if profile=='mix':profile=rng.choice(['normal','busy','load'])
        self.profile=str(profile)
        with np.load(HERE/CAL['traces'][profile]) as z:
            arr,stamp,color=(z[k] for k in ['arrival','depth','color'])
        grid=np.arange(steps)*20.
        start=rng.uniform(250,arr[-1]-grid[-1]-100)
        self.frame=np.searchsorted(arr,grid+start,side='right')-1
        self.timestamps=stamp[self.frame]-start
        self.arrival=arr[self.frame]-start
        self.rgb=color[self.frame]-start
        assert (self.arrival<=grid+1.e-6).all() and (self.timestamps<=self.arrival).all()
        assert (self.rgb<=self.arrival).all()
        self.hist=[]

def transform(points,W):
    return (points-W[:3,3])@W[:3,:3]

class D435Render:
    def __init__(self,model,seed,cal=CAL):
        self.cal=cal
        self.m=model
        self.W=np.array(cal['world_from_reference'])
        self.opt=visible()
        self.p=np.array(cal['placement']['pos']);self.R=np.array(cal['placement']['R'])
        self.pc,self.Rc=cam_color(self.p,self.R,cal)
        fx,fy,cx,cy,w,h=params(cal['depth'])
        self.m.vis.quality.offsamples=0
        self.ren=mj.Renderer(self.m,h,w,max_geom=2200)
        y,x=np.mgrid[0:h,0:w]
        self.rx=(x-cx)/fx;self.ry=(y-cy)/fy
        # Priority sampling after backprojection and ROI. Same 16x16 pattern as runner2.
        pattern=np.array([[0]])
        while len(pattern)<16:
            pattern=np.block([[4*pattern,4*pattern+2],[4*pattern+3,4*pattern+1]])
        self.order=np.argsort((pattern[y%16,x%16]+np.random.default_rng(7).random(y.shape)).ravel())
        self.seed=seed
        self.roi=np.array(cal['roi_ref_m'])
        self.ztab=np.array([np.mean(v['range_mm'])/1000 for v in cal['noise']])
        self.tables={k:np.array([v[k][1] if isinstance(v[k],list) else v[k] for v in cal['noise']])
                     for k in ('jitter_mm','edge_jitter_mm','hole','edge_hole')}
        self.last=None

    def render(self,d,depth):
        if depth:
            self.ren.enable_depth_rendering()
            update(self.ren,d,self.opt,self.p,self.R,self.cal['depth'])
        else:
            self.ren.disable_depth_rendering()
            update(self.ren,d,self.opt,self.pc,self.Rc,self.cal['color'])
        return self.ren.render()

    def close(self):
        self.ren.close()

    def observe(self,depth,img,key):
        # Native depth coordinates -> RGB via the measured per-device extrinsics.
        # Match d435_live_cloud.py, including integer truncation and bounds checks.
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,int(key)]))
        a,b=self.cal['z_limits_m']
        fx,fy,cx,cy,w,h=params(self.cal['color'])
        Rdc=np.array(self.cal['ext']['R']);tdc=np.array(self.cal['ext']['t'])
        for n in (65536,len(self.order)):
            v,u=np.unravel_index(self.order[:n],depth.shape)
            z=depth[v,u].astype(float)
            mask=(z>a)&(z<b)
            v,u,z=v[mask],u[mask],z[mask]
            if not len(z):continue
            # Edge definition and distance tables as measured on the real burst.
            jump=np.maximum.reduce([abs(z-depth[(v+i).clip(0,h-1),(u+j).clip(0,w-1)])
                                  for i,j in ((2,0),(-2,0),(0,2),(0,-2),(2,2),(-2,-2),(2,-2),(-2,2))])
            edge=jump>.012
            def noise(k):
                return np.where(edge,np.interp(z,self.ztab,self.tables['edge_'+k]),
                                    np.interp(z,self.ztab,self.tables[k]))
            prob=noise('hole')
            sig=noise('jitter_mm')
            keep=rng.random(len(z))>=prob
            zz=np.rint(1000*z+rng.normal(size=len(z))*np.sqrt(np.maximum(sig*sig-1/12,0)))/1000
            pd=np.c_[self.rx[v,u]*zz,self.ry[v,u]*zz,zz]
            pc=pd@Rdc.T+tdc
            uc=(pc[:,0]*fx/pc[:,2]+cx).astype(int);vc=(pc[:,1]*fy/pc[:,2]+cy).astype(int)
            inside=(uc>=0)&(uc<w)&(vc>=0)&(vc<h)&(zz>a)&(zz<b)
            ref=transform(pd@self.R.T+self.p,self.W)
            roi=(np.abs(ref)<self.roi).all(1)&inside
            ids=np.flatnonzero(keep&roi)
            if len(ids)>=1024:break
        if not len(z) or len(ids)<1024:raise RuntimeError("insufficient D435 points, never fill with GT")
        ids=ids[:1024]
        clean=img[vc[ids],uc[ids]].astype(float)
        sg=np.asarray(self.cal['rgb_global_8bit'])
        sl=np.sqrt(np.maximum(np.asarray(self.cal['rgb_jitter_8bit'])**2-sg**2,0))
        col=np.rint(clean+rng.normal(size=3)*sg+rng.normal(size=clean.shape)*sl).clip(0,255)
        points=np.c_[ref[ids],col/255.].astype('f')
        assert np.isfinite(points).all()
        return points,dict(missing=float(1.-keep[roi].mean()),rgb_mae=float(abs(clean-col).mean()),
            depth_rmse=float(np.sqrt(np.mean((z[ids]-zz[ids])**2))*1000),
            valid_count=int(np.sum(keep&roi)),median_z=float(np.median(zz[ids])))

class TrainD435:
    """Apply lab meshes/materials to the measured hand frames in the Stage 2 simulator."""
    def __init__(self,e,seed,profile='mix'):
        self.clock=D435Clock(seed,profile)
        m=self.model=mj.MjModel.from_xml_path(str(LAB))
        self.d=mj.MjData(m);mj.mj_forward(m,self.d)
        self.sensor=D435Render(m,seed)
        src=e.batch.physics.model
        match={'l_wrist':'left_wrist','r_wrist':'right_wrist'}
        gids=[];bids=[];offsets=[];rotations=[]
        # The last revolute joint is upstream of these bodies. Express the rigid
        # flange and last link in wrist coordinates, without any arm reference.
        rigid={k+side:w for side,w in [('L','l_wrist'),('R','r_wrist')]
               for k in ('Link7_','TCP_Link_')}
        for i,b in enumerate(m.geom_bodyid):
            body=m.body(b).name
            if body in rigid and m.geom_group[i] in (0,1,4,5):
                name=rigid[body]
                wrist=m.body(name).id
                assert m.body_weldid[b]==m.body_weldid[wrist]
                inv=self.d.xmat[wrist].reshape(3,3).T
                offsets.append(inv@(self.d.geom_xpos[i]-self.d.xpos[wrist]))
                rotations.append(inv@self.d.geom_xmat[i].reshape(3,3))
                gids.append(i);bids.append(src.body(match[name]).id)
            elif body.startswith(('l_','r_')) and m.geom_group[i] in (0,1,4,5):
                offsets.append(m.geom_pos[i].copy())
                rotations.append(Rotation.from_quat(m.geom_quat[i,[1,2,3,0]]).as_matrix())
                gids.append(i);bids.append(src.body(match.get(body,body)).id)
            elif b and body!='cube1':
                m.geom_group[i]=3
        self.g=np.array(gids);self.b=np.array(bids)
        self.local=np.stack(rotations);self.offsets=np.stack(offsets)
        self.cube=m.geom('cube1_collision').id
        self.times=[]

    def render_pose(self,e,isdepth):
        src=e.batch.physics.data[0];g=self.g;d=self.d
        W=self.sensor.W;G=W[:3,:3];t=W[:3,3]
        bR=G@src.xmat[self.b].reshape(-1,3,3)
        d.geom_xpos[g]=src.xpos[self.b]@G.T+t+np.einsum('nij,nj->ni',bR,self.offsets)
        d.geom_xmat[g]=(bR@self.local).reshape(-1,9)
        # The object is used here only to draw the scene.
        p=e._state.object_pose[0].numpy()
        d.geom_xpos[self.cube]=G@p[:3]+t
        d.geom_xmat[self.cube]=(G@Rotation.from_quat(p[3:]).as_matrix()).ravel()
        return self.sensor.render(d,isdepth)

    def get(self,e,k,virtual):
        c=self.clock
        assert k==len(c.hist)
        c.hist.append((e.batch.physics.data[0].qpos.copy(),e._state.object_pose[0].numpy().copy()))
        if not k or c.frame[k]!=c.frame[k-1]:
            old=c.at(e,k,virtual,c.timestamps[k])
            self.depth=self.render_pose(old,True)
            old=c.at(e,k,virtual,c.rgb[k])
            self.rgb=self.render_pose(old,False)
            self.current,self.diag=self.sensor.observe(self.depth,self.rgb,c.frame[k])
        return self.current,self.diag,c.features(k)
    def close(self):
        self.sensor.close()
