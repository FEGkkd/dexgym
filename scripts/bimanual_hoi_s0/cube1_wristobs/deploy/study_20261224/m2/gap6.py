import sys,json,numpy as np; from pathlib import Path; from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/m2/home/dexgym/tools/pose_policy"); import pose_core as C
F=Path("/DATA/dexgym/wristobs/tmp/flip"); run=F/"runs/20261224T202642"; meta=json.loads((run/"meta.json").read_text()); cal=json.loads((F/"runs/cal.json").read_text())
b=C.Bundle(Path("/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy/new1_v_42000_low.npz")); g=C.Geometry(b,cal); ref=b.d["object_ref"]
P=np.load(run/"poses.npy"); P=P[P[:,0]!=0]; st=np.load(run/"stamps.npy"); info=np.load(run/"info.npy"); t0=meta["t0"]; print("poses columns",P.shape,"stamps",st.shape,"info",info.shape,"dt pose",np.median(np.diff(P[:,0])))
sym=[np.block([[np.asarray(s)[:3,:3],np.zeros((3,1))],[np.zeros((1,3)),1]]) for s in C.box_rotations()]; last=None
T=(P[:,0]-(t0 if P[0,0]>t0*.5 else 0))/1e9; print("first",T[:2],T[-1])
R0=C.mat(ref[0]); x=[g.reference_camera@C.mat(p) for p in P[:,2:]]; s=min(sym,key=lambda s:C.angle((C.inv(R0)@x[8]@s)[:3,:3]))
for i in range(len(P)):
    t=T[i]
    if not 3.7<t<5.3: continue
    if i%3 and not (i and T[i]-T[i-1]>.05): continue
    k=min(len(ref)-1,max(0,int(t*50)-9)); m=x[i]@s; d=C.inv(C.mat(ref[k]))@m; print("%.2f s dt %3d ms | mm %s | rot %s | %s"%(t,1e3*(T[i]-T[i-1]),(1e3*d[:3,3]).round(0).astype(int),Rot.from_matrix(d[:3,:3]).as_rotvec(degrees=True).round(0).astype(int),(1e3*m[:3,3]).round(0).astype(int)))
