# track.py [ROBOT] GROUP/POLICY...: how closely the block follows the reference, not only whether it is kept (2026-12-25 18:55: k6_20000 finished 47 of 47 but was visibly worse than fc46 on the robot).
# GROUP: folder under sim2sim (wildcards allowed).  Per policy: finished; clean = finished and never more than 30 deg off after 2 s; mean error; seconds over 20 deg; share of hands over 18 deg in the second turn
# and over 25 deg in the third.  Times are those of the 14.1 s motion; packages of the slowed clip are mapped back with old_frame_of_new.npy.  ROBOT: the same for the robot runs of 12-24 and 12-25.
import sys,json,glob,os,numpy as np; from pathlib import Path; from multiprocessing import Pool
os.chdir("/DATA/dexgym/wristobs/tmp/m2"); src=open('phase46.py').read(); exec(src[:src.index('def paths')])
A="/DATA/dexgym/wristobs/code/artifacts/"; TN=np.load(A+"cube_new1s/old_frame_of_new.npy"); IS=np.linalg.inv(np.stack([C.mat(p) for p in np.load(A+"cube_new1s/deploy/base.npz")["object_ref"]]))
def one(a):
    f,slow=a; I=IS if slow else IR; N=len(I)+5
    try: c=np.load(f)["cube"]
    except Exception: return None
    if len(c)<N: return None
    M=[C.mat(p) for p in c[:N]]; s=min(sym,key=lambda s:C.angle((I[0]@M[5]@s)[:3,:3])); D=np.stack([I[min(max(0,k-9),len(I)-1)]@M[k]@s for k in range(N)])
    return np.degrees(np.arccos(((np.trace(D[:,:3,:3],axis1=1,axis2=2)-1)/2).clip(-1,1))),1e3*np.linalg.norm(D[:,:3,3],axis=1)
def row(tag,X,n,slow=False):
    if not X: print("%-24s 0 / %d"%(tag,n)); return
    L=len(X[0][0]); o=np.interp(np.maximum(np.arange(L)-9,0),np.arange(len(TN)),TN)/50+.18 if slow else np.arange(L)/50; E=np.stack([x[0] for x in X]); P=np.stack([x[1] for x in X]); w=lambda a,b:np.nanmax(E[:,(o>=a)&(o<b)],1)
    a,b,m=w(4.0,5.0),w(10.9,12.8),w(2,14.5); print("%-24s finished %2d / %2d | clean %2d (%3.0f %%) | mean %4.1f deg %3.1f mm | over 20 deg %.2f s | second turn median %2.0f, >18 deg %3.0f %% | third turn median %2.0f, >25 deg %3.0f %%"%(tag,len(X),n,(m<30).sum(),100*(m<30).sum()/n,np.nanmean(E[:,100:]),np.nanmean(P[:,100:]),(E[:,100:]>20).sum(1).mean()/50,np.median(a),100*(a>18).mean(),np.median(b),100*(b>25).mean()))
RB=dict(fc46="20261225T131022 20261225T131221 20261225T131343 20261225T131457 20261225T131628 20261225T131755",v42="20261224T201827 20261224T201943 20261224T202123 20261224T202256 20261224T202530 20261224T202755",k6="20261225T183525 20261225T183756 20261225T183918")
def rb(r):
    e=robot(r)[0]; return np.linalg.norm(e[:,3:],axis=1),np.linalg.norm(e[:,:3],axis=1)
if __name__=="__main__":
    with Pool(8) as p:
        for a in sys.argv[1:]:
            if a=="ROBOT":
                for k,v in RB.items(): row("ROBOT "+k,p.map(rb,v.split()),len(v.split()))
                continue
            g,q=a.rsplit("/",1); fs=sorted(glob.glob(A+f"cube_new1/sim2sim/{g}/{q}__*/hands.npz")); z=A+f"cube_new1/deploy/new1_{q}_low.npz"; slow=os.path.exists(z) and "new1s" in str(np.load(z)["info"])
            row(a.replace("my_",""),[x for x in p.map(one,[(f,slow) for f in fs]) if x is not None],len(fs),slow)
