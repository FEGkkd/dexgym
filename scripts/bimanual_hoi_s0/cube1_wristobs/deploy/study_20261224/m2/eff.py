# per run: error statistics against the reference (nearest of the block's symmetries kept from the start), arm lag behind the command
import sys,json,numpy as np; from pathlib import Path; from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/m2/home/dexgym/tools/pose_policy"); import pose_core as C
W="/DATA/dexgym/wristobs/tmp/"; cal=json.loads(Path(W+"flip/runs/cal.json").read_text()); b=C.Bundle(Path("/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy/new1_v_42000_low.npz")); g=C.Geometry(b,cal); ref=b.d["object_ref"]
sym=[np.block([[np.asarray(s)[:3,:3],np.zeros((3,1))],[np.zeros((1,3)),1]]) for s in C.box_rotations()]
def one(a):
    lab,r=a; run=next(Path(W+d+r) for d in ("flip/runs/","m2/runs/") if Path(W+d+r+"/meta.json").exists()); t0=json.loads((run/"meta.json").read_text())["t0"]; P=np.load(run/"poses.npy"); P=P[P[:,0]!=0]; T=(P[:,0]-(t0 if P[0,0]>t0*.5 else 0))/1e9
    x=[g.reference_camera@C.mat(p) for p in P[:,2:]]; f=lambda t:min(len(ref)-1,max(0,int(t*50)-9)); s=min(sym,key=lambda s:C.angle((C.inv(C.mat(ref[f(T[8])]))@x[8]@s)[:3,:3]))
    D=np.array([[(lambda d:(Rot.from_matrix(d[:3,:3]).magnitude()*57.2958,1e3*np.linalg.norm(d[:3,3])))(C.inv(C.mat(ref[f(t)]))@m@s)] for t,m in zip(T,x) if t<14.3])[:,0]; t=T[T<14.3]
    n=int((np.load(run/"info.npy")[:,0]>0).sum()); c=np.load(run/"cmd.npy")[:n]; j=np.load(run/"joints.npy")[:n]; lag=np.degrees(np.abs(c[:-1,:14]-j[1:,:14])).max()
    w=lambda a,b:D[(t>=a)&(t<b),0]; return lab,r[9:],n,w(2.6,4.3).max(),w(4.5,14.3).max(),w(5,14.3).mean(),D[(t>=5),1].mean(),D[-1],lag
from multiprocessing import Pool
A=[(l,r) for l,q in (("v42",sys.argv[1]),("h1",sys.argv[2])) for r in q.split(",")]
with Pool(6) as p: R=p.map(one,A)
print("policy run controls | max deg 2.6-4.3 s | max deg after 4.5 | mean deg after 5 | mean mm after 5 | end deg, mm | arm lag max deg")
for x in R: print(x[0],x[1],x[2],"| %3.0f | %3.0f | %4.1f | %4.1f | %3.0f %3.0f | %.2f"%(x[3],x[4],x[5],x[6],x[7][0],x[7][1],x[8]))
