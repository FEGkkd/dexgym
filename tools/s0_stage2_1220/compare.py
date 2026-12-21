"""Compare a mixed point raster against calibrated, native-resolution MuJoCo depth."""
import json, argparse, time
import numpy as np
import torch
from scipy.spatial import cKDTree
from projector import D435, ROOT
import csv
def iou(a,b): return (a & b).sum()/max(1,(a | b).sum())
def vox(p):
    q=np.floor((p-np.array([-.250,-.164,-.220]))/.0125).astype(int)
    cells=np.zeros((40,24,32),bool)
    cells[tuple(q[((q>=0)&(q<[40,24,32])).all(-1)].T)]=1
    return cells
def inside(p):
    return ((p>=[-.250,-.164,-.220])&(p<[.250,.136,.180])).all(-1)
def reference(cam,rz):
    pix,z,cls=rz['pix'],rz['z'],rz['label']
    v,u=np.divmod(pix,848)
    uv=np.stack((u,v),1)
    ray=(uv-cam.depth[2:].numpy())/cam.depth[:2].numpy()
    pd=np.c_[ray*z[:,None],z]
    w=pd@cam.r.numpy().T+cam.o.numpy()
    colors=pd@cam.dc.numpy()+cam.dc_t.numpy()
    st=colors[:,:2]/colors[:,2:]*cam.color[:2].numpy()+cam.color[2:].numpy()
    mask=(np.abs(w)<cam.roi.numpy()).all(-1)&((st>=0)&(st<[848,480])).all(-1)
    ids=np.flatnonzero(mask)
    sel=ids[cam.native_priority[pix[ids]].argsort()[:1024]]
    s=cam.s
    if cam.native:
        # Native priority rays are integer pixels and can be matched exactly.
        ix=(cam.uv[:,1]*848+cam.uv[:,0]).numpy().astype(np.int64)
        buf=np.zeros(848*480,np.uint8);buf[pix[mask]]=cls[mask]
        depth=np.zeros_like(buf,dtype=np.float32);depth[pix[mask]]=z[mask]
        return buf[ix]!=0,buf[ix]==2,depth[ix],w[sel],cls[sel],w[mask]
    # Pixel centre at half a native pixel: average coverage and depth on
    # the four central samples of each block. A 2:2 tie counts as visible.
    y=(v%s-s//2);x=(u%s-s//2)
    center=(x>=-1)&(x<=0)&(y>=-1)&(y<=0)&mask
    pos=(v[center]//s)*cam.w+u[center]//s
    count=lambda values:np.bincount(pos,weights=values,minlength=cam.h*cam.w)
    cnt=count(None)
    return cnt>=2,count(cls[center]==2)>=2,count(z[center])/np.maximum(cnt,1),w[sel],cls[sel],w[mask]
def one(cam,a,k):
    with np.load(ROOT/'checks/ref'/f'{k:03d}.npz') as f:
        ref,box,refz,pr,cl,full=reference(cam,f)
    m=a['mask']&a['roi'];b=m&(cam.idx.numpy()[a['ids']]==54)
    z=a['z'];both=m&ref
    dz=abs(z[both]-refz[both])*1000
    p=a['cloud'][a['keep'],:3]
    n=a['box'].sum();t=(cl==2).sum()
    dist=cKDTree(full).query(p)[0]*1000
    gap=cKDTree(pr).query(p)[0]*1000
    reverse=cKDTree(p).query(pr)[0]*1000
    body=a['keep']&~a['extra']
    return dict(k=int(k),iou=iou(m,ref),cube_iou=iou(b,box),
                cube_leak=(b&~box).sum()/max(1,b.sum()),cube_missing=(box&~b).sum()/max(1,box.sum()),
                z50=np.median(dz),z90=np.percentile(dz,90),z_bad=(dz>10).mean(),
                surface50=np.median(dist),surface90=np.percentile(dist,90),
                vox_iou=iou(vox(p),vox(pr)),nn2=(np.r_[gap,reverse]<=2).mean(),
                box_delta=abs(int(n)-int(t))/max(1,t),box_n=n,ref_n=t,
                lost=1-inside(a['cloud'][body,:3]).mean(),available=a['available'])
def summarize(rows):
    return {k:np.round(np.percentile([r[k] for r in rows],[0,10,50,90,100]),5).tolist()
            for k in rows[0] if k!='k'}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stride',type=int,default=4)
    ap.add_argument('--template',default='surfaces')
    ap.add_argument('--radius',type=float,default=4.6)
    ap.add_argument('--out',default='compare')
    ap.add_argument('--every',type=int,default=1)
    ap.add_argument('--centre',action='store_true')
    args=ap.parse_args()
    base=ROOT/'checks'
    cam=D435(path=base/(args.template+'.npz'),stride=args.stride,radius_mm=args.radius,native=not args.centre)
    pat=np.array([[0]])
    while len(pat)<16:pat=np.block([[4*pat,4*pat+2],[4*pat+3,4*pat+1]])
    y,x=np.mgrid[0:480,0:848]
    cam.native_priority=(pat[y%16,x%16]+np.random.default_rng(7).random(x.shape)).ravel()
    data=np.load(base/'nominal.npz')
    g,o=(torch.from_numpy(data[k]) for k in ('geo','obj'))
    frames=json.loads((base/'ref/frames.json').read_text())['k'][::args.every]
    rows=[];t=time.monotonic()
    for st in range(0,len(frames),8):
        keys=frames[st:st+8];r=cam(g[keys],o[keys],'L1b',diag=True)
        for j,k in enumerate(keys): rows.append(one(cam,{name:v[j].numpy() for name,v in r.items()},k))
    all_stats=summarize(rows)
    print('frames',len(rows),'seconds',time.monotonic()-t,all_stats)
    with (base/(args.out+'.csv')).open('w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
    payload=dict(args=vars(args),frames=len(rows),quantiles=['min','p10','median','p90','max'],all=all_stats)
    for low,high in [(230,270),(450,540)]:
        sub=[r for r in rows if low<=data['cursor'][r['k']]<=high]
        if sub:payload[f'ref_{low}_{high}']=dict(n=len(sub),stats=summarize(sub))
    payload['candidate_gates']={k:bool(all_stats[k][2]>=.85) for k in ('iou','cube_iou')}
    payload['candidate_gates'].update(z50=all_stats['z50'][2]<=2,surface50=all_stats['surface50'][2]<=2,
         box_delta=all_stats['box_delta'][2]<=.15 and all_stats['box_delta'][3]<=.30)
    (base/(args.out+'.json')).write_text(json.dumps(payload,indent=2)+'\n')
if __name__=='__main__': main()
