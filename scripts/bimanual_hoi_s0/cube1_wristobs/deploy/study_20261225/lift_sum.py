# right end height against the reference (mm) after letting go at 7.4 s, per robot run and variant; robot values beside it
import sys,glob,os,numpy as np; from pathlib import Path
src=open('deep46c.py').read(); exec(src[:src.index('with Pool')]); B="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/lift46/"
def one(f):
    c=np.load(f)["cube"]; n=min(len(c),455); 
    if n<430: return None
    M=np.stack([C.mat(p) for p in c[:n]]); s=min(sym,key=lambda s:C.angle((IR[0]@M[5]@s)[:3,:3])); D=np.stack([IR[max(0,k-9)]@M[k]@s for k in range(n)]); e=np.einsum('kij,ej->kei',RF[:n]@D,H)-np.einsum('kij,ej->kei',RF[:n],H); return 1e3*e[:,:,2]
def endz(ev): n=len(ev); D=np.tile(np.eye(4),(n,1,1)); D[:,:3,3]=ev[:,:3]/1e3; D[:,:3,:3]=Rot.from_rotvec(ev[:,3:],degrees=True).as_matrix(); return 1e3*(np.einsum('kij,ej->kei',RF[:n]@D,H)-np.einsum('kij,ej->kei',RF[:n],H))[:,:,2]
print("highest right end 7.7-8.5 s, mm | robot ; simulation per hand")
for r in range(6):
    print("run",r+1,"robot %3.0f"%endz(E[r])[385:425,0].max(),"|"," | ".join(v+" "+str([None if x is None else int(round(x[385:425,0].max())) for x in map(one,sorted(glob.glob(B+f"{v}f{r+1}__*/hands.npz")))]) for v in ("fit","mid4","mu3","both")))
