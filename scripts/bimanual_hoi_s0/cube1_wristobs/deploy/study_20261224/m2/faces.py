# per run: which face (box symmetry) the block shows against the reference at the start and over time, true turn error without choosing the nearest symmetry again
import sys,json,numpy as np; from pathlib import Path; from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/m2/home/dexgym/tools/pose_policy"); import pose_core as C
F=Path("/DATA/dexgym/wristobs/tmp/flip"); cal=json.loads((F/"runs/cal.json").read_text()); b=C.Bundle(Path("/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy/new1_v_42000_low.npz")); g=C.Geometry(b,cal); ref=b.d["object_ref"]
sym=[np.block([[np.asarray(s)[:3,:3],np.zeros((3,1))],[np.zeros((1,3)),1]]) for s in C.box_rotations()]
name=lambda s:"%s"%Rot.from_matrix(s[:3,:3]).as_rotvec(degrees=True).round(0).astype(int).tolist()
for r in sys.argv[1:]:
    run=F/"runs"/r; meta=json.loads((run/"meta.json").read_text()); P=np.load(run/"poses.npy"); P=P[P[:,0]!=0]; t0=meta["t0"]; T=(P[:,0]-(t0 if P[0,0]>t0*.5 else 0))/1e9
    x=[g.reference_camera@C.mat(p) for p in P[:,2:]]; near=lambda i:min(range(len(sym)),key=lambda k:C.angle((C.inv(C.mat(ref[min(len(ref)-1,max(0,int(T[i]*50)-9))]))@x[i]@sym[k])[:3,:3]))
    n=[near(i) for i in range(len(P))]; s0=max(set(n[:20]),key=n[:20].count); ch=[(round(float(T[i]),2),name(sym[n[i]])) for i in range(1,len(n)) if n[i]!=n[i-1]]
    e=lambda i,k:C.inv(C.mat(ref[min(len(ref)-1,max(0,int(T[i]*50)-9))]))@x[i]@sym[k]; end=e(len(P)-1,s0)
    jump=[(round(float(T[i]),2),int(C.angle((C.inv(x[i-1])@x[i])[:3,:3])*(57.2958 if C.angle((C.inv(x[i-1])@x[i])[:3,:3])<3.2 else 1))) for i in range(1,len(P)) if Rot.from_matrix((C.inv(x[i-1])@x[i])[:3,:3]).magnitude()>.6]
    st=np.median([np.r_[1e3*e(i,s0)[:3,3],Rot.from_matrix(e(i,s0)[:3,:3]).as_rotvec(degrees=True)] for i in range(10)],0).round(0).astype(int).tolist()
    print(r,"start face",name(sym[s0]),"start off",st,"| end with the SAME face: %.0f deg, rot %s"%(np.degrees(Rot.from_matrix(end[:3,:3]).magnitude()),Rot.from_matrix(end[:3,:3]).as_rotvec(degrees=True).round(0).astype(int).tolist()),"| nearest face changes",ch[:6],"| jumps",jump[:6])
