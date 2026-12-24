# question 2: s39000 flies from the recorded state of the failed runs (130614 G, 130909 H, 175227 U, 175429 V) at control T; single action parts come from x41000. Adds the two evening runs to the replay inputs in tmp/m2/a/rep
import sys,json,shutil; sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/why"); from lib import *; from scipy.spatial.transform import Rotation as Rot
out=Path(W+"tmp/m2/a/rep"); out.mkdir(exist_ok=True); cal=json.loads((RUNS/"cal.json").read_text()); starts={}
for name,r in dict(G="130614",H="130909",U="175227",V="175429",L="163822",P="164458",X="172811",Y="173151").items():
    run=[p for p in RUNS.iterdir() if p.name.endswith(r)][0]; g=C.Geometry(B0,cal); meta=json.loads((run/"meta.json").read_text()); ref=C.mat(B0.d["object_ref"][0]); n=int((np.load(run/"info.npy")[:,0]>0).sum()); np.save(out/f"{name}.npy",np.load(run/"cmd.npy")[:n])
    t=np.load(run/"stamps.npy")[:n,0]-meta["t0"]; poses=np.load(run/"poses.npy"); poses=poses[(poses[:,0]!=0)&(np.abs(poses[:,5:]).sum(1)>0)]; x=[g.reference_camera@C.mat(p) for p in poses[:,2:]]
    sym=[np.block([[np.asarray(s)[:3,:3],np.zeros((3,1))],[np.zeros((1,3)),1]]) for s in C.box_rotations()]; s=min(sym,key=lambda s: C.angle((C.inv(ref)@x[8]@s)[:3,:3])); first=[C.inv(ref)@p@s for p in x[:20]]
    starts[name]=np.median([np.r_[1e3*k[:3,3],Rot.from_matrix(k[:3,:3]).as_rotvec(degrees=True)] for k in first],0).round(1).tolist(); np.save(out/f"{name}_cube.npy",np.array([C.pose7(x[min(np.searchsorted(poses[:,0],v),len(x)-1)]@s) for v in t])); print(name,n,starts[name],meta["calibration"])
(out/"starts.json").write_text(json.dumps(starts))
a=open(W+"tmp/why/cases_why.py").read(); assert a.count("H='/DATA/dexgym/wristobs/tmp/why/rep/'")==1; open(W+"tmp/m2/a/cases_a.py","w").write(a.replace("H='/DATA/dexgym/wristobs/tmp/why/rep/'","H='/DATA/dexgym/wristobs/tmp/m2/a/rep/'"))
