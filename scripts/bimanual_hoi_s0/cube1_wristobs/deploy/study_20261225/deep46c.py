# height of both block ends against the reference, arm margin, and what in the start or the first turn goes with a slow second turn (robot of both policies, simulation)
import sys,json,glob,numpy as np; from pathlib import Path
src=open('phase46.py').read(); exec(src[:src.index('def paths')])
from multiprocessing import Pool
S8=np.stack([s[:3,:3] for s in sym]); ax=[i for i in range(3) if any(abs(abs(s[i,i])-1)<1e-6 and abs(np.trace(s)-1)<1e-6 for s in S8)]; print("long axis of the block (90 deg turns about it are symmetric):",ax); a=ax[0]; H=np.zeros((2,4)); H[:,3]=1; H[0,a]=.049; H[1,a]=-.049
z=np.load("deep46.npz",allow_pickle=True); E,SE,L,SL=[z[k] for k in ("E","SE","L","SL")]
RF=np.stack([C.mat(ref[max(0,k-9)]) for k in range(NK)])
def ends(ev):  # world height (mm) of the two ends minus the reference
    D=np.tile(np.eye(4),(len(ev),1,1)); D[:,:3,3]=ev[:,:3]/1e3; D[:,:3,:3]=Rot.from_rotvec(ev[:,3:],degrees=True).as_matrix(); M=RF@D; return 1e3*(np.einsum('kij,ej->kei',M,H)-np.einsum('kij,ej->kei',RF,H))
with Pool(6) as p: RE=np.stack(p.map(ends,list(E))); SQ=np.stack(p.map(ends,list(SE)))
u=RF[:,:3,a]; print("ends in the world at 8.2 s: end A direction",u[410].round(2).tolist())
print("  t | height of end A per run ; sim median [5,95] | end B per run ; sim")
for t in np.arange(7.4,9.01,.2):
    k=int(t*50); f=lambda e:"%s ; %.0f [%.0f,%.0f]"%(RE[:,k,e,2].round(0).astype(int).tolist(),*np.percentile(SQ[:,k,e,2],[50,5,95])); print(f"{t:5.1f} | {f(0)} | {f(1)}")
print("lowest end between 7.6 and 9.0 s: robot",RE[:,380:450,:,2].min((1,2)).round(0).astype(int).tolist(),"| sim median/5%/1%",np.percentile(SQ[:,380:450,:,2].min((1,2)),[50,5,1]).round(0).tolist())
n=lambda x:np.linalg.norm(x[...,3:],axis=-1); print("lag about the long axis at 5.6 s (robot):",E[:,280,3+a].round(0).tolist(),"at 4.3 s",E[:,215,3+a].round(0).tolist(),"at 2.0 s",E[:,100,3+a].round(1).tolist(),"at 3.0 s total deg",n(E)[:,150].round(0).tolist())
y=n(SE)[:,240:300].max(1); X=dict(start_mm=np.linalg.norm(SE[:,5:15,:3].mean(1),axis=1),start_deg=n(SE)[:,5:15].mean(1),long2=SE[:,100,3+a],err3=n(SE)[:,150],lag43=n(SE)[:,215]); print("sim: correlation with the largest error 4.8-6 s",{k:round(float(np.corrcoef(v,y)[0,1]),2) for k,v in X.items()}); yr=n(E)[:,240:300].max(1); print("robot values",{"start_deg":n(E)[:,5:15].mean(1).round(1).tolist(),"err3":n(E)[:,150].round(0).tolist(),"lag43":n(E)[:,215].round(0).tolist(),"second":yr.round(0).tolist()})
