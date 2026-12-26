# prep.py: robot pictures by time stamp, block poses in the policy's block frame, face colours of the real block, demonstration picture per control
import sys,os,io,json,pickle,glob,contextlib,numpy as np
from PIL import Image
V='/DATA/dexgym/wristobs/tmp/video'; F='/DATA/dexgym/wristobs/tmp/flip'; RUN='20261224T164723'; t0=json.load(open(f'{F}/runs/{RUN}/meta.json'))['t0']
pics=[]
for f in sorted(glob.glob(V+'/rec/*.pkl')):
    for x in pickle.load(open(f,'rb')):
        t=(x['t']-t0)/1e9
        if -.2<t<14.6: pics.append((t,x['jpg'].tobytes()))
pics.sort(key=lambda x:x[0]); tp=np.array([p[0] for p in pics]); print('robot pictures',len(pics),tp[0],tp[-1],'largest gap ms',1e3*np.diff(tp).max())
os.makedirs(V+'/rob',exist_ok=True)
for i,(t,j) in enumerate(pics): open(f'{V}/rob/{i:04d}.jpg','wb').write(j)
os.chdir(F); src=open('runtab.py').read().split("for t in np.arange(.5")[0].replace('out.append((','TT.append((x[0]/1e9,T.copy())); out.append((')
sys.argv=['x','pose_core_new.py','../../code/artifacts/cube_new1/deploy/new1_h1_41000_low.npz','runs',RUN]; g={'TT':[]}
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src,'runtab','exec'),g)
o=g['o']; TT=g['TT']; tT=np.array([a for a,_ in TT]); T=np.stack([b for _,b in TT])
cal=json.load(open('runs/cal.json')); b=np.load('../../code/artifacts/cube_new1/deploy/new1_h1_41000_low.npz',allow_pickle=True); W=b['world_from_reference']; RC=np.linalg.inv(W)@np.array(cal['T_simworld_camera']); K=np.array(cal['camera']['K'])*960/848; K[2,2]=1; CR=np.linalg.inv(RC)
h=np.array([.024975,.024975,.049935]); cols=[[] for _ in range(6)]
for i,(t,j) in enumerate(pics):
    if t<0 or t>14.3: continue
    q=int(np.argmin(abs(tT-t)))
    if abs(tT[q]-t)>.03: continue
    im=np.asarray(Image.open(io.BytesIO(j)).convert('RGB')).astype(float); X=T[q]
    for f in range(6):
        n=np.zeros(3); n[f//2]=1-2*(f%2); c=X[:3,:3]@(n*h)+X[:3,3]
        if -(X[:3,:3]@n)@c/np.linalg.norm(c)<(.5 if f<4 else .22): continue
        for u in np.linspace(-.55,.55,7):
            for v in np.linspace(-.55,.55,7):
                a=[x for x in range(3) if x!=f//2]; p=n*h; p[a[0]]=u*h[a[0]]; p[a[1]]=v*h[a[1]]; y=X[:3,:3]@p+X[:3,3]; y=K@y; px=y[:2]/y[2]; r=im[int(px[1]),int(px[0])]
                if r.max()>(75 if f<4 else 45) and (f<4 or r.max()-r.min()>25): cols[f].append(r)
C=[np.median(c,0).round().astype(int).tolist() if len(c)>50 else None for c in cols]; 
print('spread',[np.percentile(c,(25,75),axis=0).round().astype(int).tolist() if len(c)>50 else None for c in cols]); print('face colours +x -x +y -y +z -z',C,[len(c) for c in cols])
D=np.load('/DATA/dexgym/easy3/screen/db/trajectories/station_20261222/0fa188a9/001722_002318/robot_reference_50hz.npz',allow_pickle=True)['timestamps_ns']; s=np.load(V+'/new1_v3a.npz')['src']
rgb=[l.strip().split(',') for l in open(V+'/src/rgb.csv')][1:]; rt=np.array([int(x[1]) for x in rgb]); ref=np.clip(np.arange(714)-9,0,704); clip=s[np.clip(ref-10,0,694)]
ns=D[0]+(clip*20e6).astype(np.int64); pick=np.array([int(np.argmin(abs(rt-x))) for x in ns]); early=np.array([clip[k]<=605 for k in range(714)]); print('demo picture k=0,94,95,100,200,713:',pick[[0,94,95,100,200,713]],'held until control',int(early.sum()),'largest picture offset ms',max(abs(rt[pick]-ns))/1e6)
np.savez(V+'/prep.npz',tp=tp,o=o,tT=tT,T=T,colours=np.array([c or [128,128,128] for c in C]),pick=pick,early=early,ref=ref,RC=RC,W=W,K=K,cam=np.array(cal['T_simworld_camera']))
