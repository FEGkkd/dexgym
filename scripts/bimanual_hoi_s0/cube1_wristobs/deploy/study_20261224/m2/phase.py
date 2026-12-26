# where the six successful robot runs of v42000 leave the range of the simulated runs of the same policy: block error (deg, mm), and finger load (command minus angle)
import sys,json,glob,numpy as np; from pathlib import Path; from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/m2/home/dexgym/tools/pose_policy"); import pose_core as C
W="/DATA/dexgym/wristobs/tmp/"; cal=json.loads(Path(W+"flip/runs/cal.json").read_text()); b=C.Bundle(Path("/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy/new1_v_42000_low.npz")); g=C.Geometry(b,cal); ref=np.asarray(b.d["object_ref"]); IR=np.linalg.inv(np.stack([C.mat(p) for p in ref]))
sym=[np.block([[np.asarray(s)[:3,:3],np.zeros((3,1))],[np.zeros((1,3)),1]]) for s in C.box_rotations()]; NK=700
def ev(M): D=np.stack([IR[max(0,k-9)]@M[k] for k in range(len(M))]); return np.c_[1e3*D[:,:3,3],Rot.from_matrix(D[:,:3,:3]).as_rotvec(degrees=True)]
def robot(r):
    run=Path(W+"flip/runs/"+r); t0=json.loads((run/"meta.json").read_text())["t0"]; P=np.load(run/"poses.npy"); P=P[P[:,0]!=0]; T=P[:,0]/1e9; st=(np.load(run/"stamps.npy")[:714,0]-t0)/1e9
    x=[g.reference_camera@C.mat(p) for p in P[:,2:]]; s=min(sym,key=lambda s:C.angle((IR[0]@x[8]@s)[:3,:3])); M=np.stack([x[min(np.searchsorted(T,t),len(x)-1)]@s for t in st[:NK]])
    return ev(M),np.degrees(np.load(run/"cmd.npy")[:NK,14:]-np.load(run/"joints.npy")[:NK,14:])
def sim(f):
    z=np.load(f); c=z["cube"]; h=z["hands"]
    if len(c)<NK: return None
    M=np.stack([C.mat(p) for p in c[:NK]]); s=min(sym,key=lambda s:C.angle((IR[0]@M[5]@s)[:3,:3])); return ev(M@s),np.degrees(h[:NK,:40]-h[:NK,40:])
from multiprocessing import Pool
RR="20261224T201827 20261224T201943 20261224T202123 20261224T202256 20261224T202530 20261224T202755".split(); FF=sorted(glob.glob("/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/single4*_x1_*/v42__*/hands.npz"))
with Pool(6) as p: R=p.map(robot,RR); S=[x for x in p.map(sim,FF) if x is not None]
print("robot runs",len(R),"simulated",len(S)); re=np.stack([x[0] for x in R]); se=np.stack([x[0] for x in S]); rl=np.stack([x[1] for x in R]); sl=np.stack([x[1] for x in S]); np.savez(W+"m2/phase.npz",re=re,se=se,rl=rl,sl=sl)
n=lambda a,i:np.linalg.norm(a[...,i],axis=-1); q=lambda a:"%4.0f [%3.0f,%3.0f]"%tuple(np.percentile(a,[50,10,90]))
print("window | angle robot med [10,90] sim | position mm robot, sim | component with the largest shift (robot-sim medians; x y z mm, rx ry rz deg)")
for a in np.arange(0,14,.5):
    k=slice(int(a*50),int(a*50+25)); A=n(re,slice(3,6))[:,k].mean(1); B=n(se,slice(3,6))[:,k].mean(1); Q=n(re,slice(0,3))[:,k].mean(1); U=n(se,slice(0,3))[:,k].mean(1); d=np.median(re[:,k].mean(1),0)-np.median(se[:,k].mean(1),0)
    print("%4.1f-%4.1f"%(a,a+.5),q(A),"|",q(B),"%s"%("*" if np.median(A)>np.percentile(B,95) else " "),"|",q(Q),"|",q(U),"%s"%("*" if np.median(Q)>np.percentile(U,95) else " "),"|",d.round(0).astype(int).tolist())
