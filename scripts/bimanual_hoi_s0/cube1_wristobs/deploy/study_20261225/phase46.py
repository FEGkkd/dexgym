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

def paths(g): return sorted(glob.glob("/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/my_mj[vw]_*/"+g+"__*/hands.npz"))
G={"46000":("20261225T131022 20261225T131221 20261225T131343 20261225T131457 20261225T131628".split(),paths("fc_46000")),"42000":("20261224T201827 20261224T201943 20261224T202123 20261224T202256 20261224T202530 20261224T202755".split(),paths("v_42000"))}
n=lambda a,i:np.linalg.norm(a[...,i],axis=-1); q=lambda a:"%4.0f [%3.0f,%3.0f]"%tuple(np.percentile(a,[50,10,90]))
with Pool(6) as p: D={k:([x[0] for x in p.map(robot,r)],[x[0] for x in p.map(sim,f) if x is not None]) for k,(r,f) in G.items()}
for k,(r,s) in D.items():
    print(k,"robot",len(r),"sim",len(s)); A=n(np.stack(r),slice(3,6)); B=n(np.stack(s),slice(3,6))
    print("  largest angle per robot run",[(int(a.max()),round(a.argmax()/50,1)) for a in A],"| time over 30 deg s",[round((a>30).mean()*14,2) for a in A],"| last",[int(a[-1]) for a in A]); print("  sim: largest median",int(np.median(B.max(1))),"p90",int(np.percentile(B.max(1),90)),"share over 30:",round((B.max(1)>30).mean(),2),"by time of the largest",np.histogram(B.argmax(1)/50,[0,2,4,6,8,10,12,14])[0].tolist())
print("window | 46000 robot, sim | 42000 robot, sim   (deg, median [10,90])")
for a in np.arange(0,14,.5):
    w=slice(int(a*50),int(a*50+25)); print("%4.1f"%a,*("| "+q(n(np.stack(x),slice(3,6))[:,w].mean(1)) for k in D for x in D[k]))
