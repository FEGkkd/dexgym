"""Offline only. Keep R3 and dynamics fixed. Test violations of the pixel-independent camera model."""
from pathlib import Path
import sys,json,warnings
import numpy as np
from scipy.ndimage import maximum_filter,minimum_filter
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import lab_r3 as lab
from r3camera import Camera,D435Render,CAL,T

class BurstNoise:
    """Reuse blocks of actual sensor errors, never the measured scene, segmentation, or absolute depth."""
    def __init__(self,seed):
        rng=np.random.default_rng(seed+798)
        with np.load(T/'s0_d435_1218/valid/burst.npz') as z:
            # 8x8 patches of sensor pixels on the 2px subsampling lattice.
            raw=z['depth'][:,::2,:848:2].copy()
        x=raw.astype('f')
        x[x==0]=np.nan
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            m=np.nanmedian(x,axis=0)
        self.raw=raw
        self.m=m
        self.n=len(raw)
        edge=(maximum_filter(np.nan_to_num(m),3)-minimum_filter(np.nan_to_num(m),3))>12
        h,w=m.shape
        oy,ox=np.mgrid[:h-7,:w-7]
        self.tiles={}
        self.describe=[]
        for b,(lo,hi) in enumerate([(420,500),(500,600),(600,750),(750,1000)]):
            for e in (0,1):
                center=(oy+4,ox+4)
                eligible=(m[center]>=lo)&(m[center]<hi)&(edge[center]==e)
                y,x0=oy[eligible],ox[eligible]
                assert len(y)>10
                k=rng.integers(0,len(y),size=(30,53))
                self.tiles[b,e]=(y[k],x0[k],rng.integers(self.n,size=k.shape))
                self.describe.append([b,e,len(y)])
    def sample(self,v,u,z,edge,frame):
        b=np.digitize(z,[.5,.6,.75])
        out=np.zeros(len(z),'f')
        for (a,e),(Y,X,phase) in self.tiles.items():
            i=np.flatnonzero((b==a)&(edge==e))
            yy,xx=v[i]//16,u[i]//16
            y=Y[yy,xx]+v[i]%16//2
            x=X[yy,xx]+u[i]%16//2
            t=(frame+phase[yy,xx])%self.n
            val=self.raw[t,y,x]
            out[i]=np.where(val>0,val-self.m[y,x],np.nan)
        return out

class FieldCamera(Camera):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        s=self.sensor
        self.burst=BurstNoise(s.seed)
        self.stats=[]
        self.frame_examples=[]
        self.delta=Rotation.from_euler('y',.5,degrees=True).as_matrix()
        self.shift=np.array([0.,.005,0.])
        s.observe=self.observe

    def observe(self,depth,img,key):
        s=self.sensor
        rng=np.random.default_rng(np.random.SeedSequence([s.seed,int(key)]))
        lo,hi=s.cal['z_limits_m']
        h,w=depth.shape
        K=np.array(s.cal['color']['k']).reshape(3,3)
        Rdc=np.array(s.cal['ext']['R'])
        tdc=np.array(s.cal['ext']['t'])
        for n in (65536,len(s.order)):
            v,u=np.unravel_index(s.order[:n],depth.shape)
            z=depth[v,u].astype(float)
            mask=(z>lo)&(z<hi)
            v,u,z=v[mask],u[mask],z[mask]
            edge=np.maximum.reduce([np.abs(z-depth[(v+i).clip(0,h-1),(u+j).clip(0,w-1)])
                    for i,j in ((2,0),(-2,0),(0,2),(0,-2),(2,2),(-2,-2),(2,-2),(-2,2))])>.012
            err=self.burst.sample(v,u,z,edge,key)
            valid=np.isfinite(err)&(np.abs(err)<=12)
            zz=np.rint(z*1000+np.where(valid,err,0))/1000
            pd=np.c_[s.rx[v,u]*zz,s.ry[v,u]*zz,zz]
            colcam=pd@Rdc.T+tdc
            uc,vc=((colcam@K.T)[:,:2]/colcam[:,2:]).astype(int).T
            inside=(uc>=0)&(uc<w)&(vc>=0)&(vc<h)&(zz>lo)&(zz<hi)
            # Fixed residual extrinsic error affects all current points, never the goal or the 667 vector.
            adjusted=pd@self.delta.T+self.shift
            ref=(adjusted@s.R.T+s.p-s.W[:3,3])@s.W[:3,:3]
            roi=(np.abs(ref)<s.roi).all(1)&inside
            ids=np.flatnonzero(roi&valid)
            if len(ids)>=1024:break
        if len(ids)<1024: raise RuntimeError('not enough visible pixels')
        ix=ids[:1024]
        raw=img[vc[ix],uc[ix]].astype(float)
        sg=np.asarray(s.cal['rgb_global_8bit'])
        sl=np.sqrt(np.maximum(np.asarray(s.cal['rgb_jitter_8bit'])**2-sg**2,0))
        rgb=np.rint(raw+rng.normal(size=3)*sg+rng.normal(size=raw.shape)*sl).clip(0,255)
        pc=np.c_[ref[ix],rgb/255].astype('f')
        stats=[100*(1-valid[roi].mean()),100*(1-valid[roi&edge].mean()),
                100*(1-valid[roi&~edge].mean()),np.sqrt(np.mean((zz[ix]-z[ix])**2))*1000,
                np.median(np.linalg.norm((adjusted-pd)[ix],axis=1))*1000,len(ids)]
        self.stats.append(stats)
        return pc,dict(valid_count=len(ids))

    def save(self,d,out):
        result=super().save(d,out)
        keys=['missing_pct','edge_missing_pct','surface_missing_pct','depth_rmse_mm','registration_shift_mm','valid_candidates']
        result['stress']={k:float(x) for k,x in zip(keys,np.median(self.stats,axis=0))}
        result['stress']['source']='valid/burst.npz, 180 frames, 8x8 patches on stride 2, depth residuals only'
        result['stress']['optical_bias']={'y_mm':5,'y_axis_deg':.5}
        np.savetxt(out/'sensor_stats.csv',self.stats,delimiter=',',header=','.join(keys))
        return result

if __name__=='__main__':
    lab.Camera=FieldCamera
    lab.main()
