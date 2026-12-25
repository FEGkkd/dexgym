# loadcheck.py: the loaded-contact measure of the training (loaded_contact.py) on recorded runs, robot and two-arm simulation, and the fingers the reference asks for.  No GPU.
import os,json,glob,sys; from pathlib import Path; import numpy as np, torch; from types import SimpleNamespace as NS
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.geometry import HandObjectGeometry
from dexgym.tasks.direct.bimanual_hoi_s0.loaded_contact import LoadedContactBonus
from scipy.spatial.transform import Rotation as Rot
W="/DATA/dexgym/wristobs/"; torch.set_num_threads(4)
asset,model,reference,starts=open_cube1_scene(Path(os.environ['LIBRARY']),os.environ['CLIP'],None,Path(os.environ['Q'])); G=HandObjectGeometry(model).float(); ref={k:torch.as_tensor(np.array(getattr(reference,k)),dtype=torch.float32) for k in ("hand_points_ref","object_pose_ref","wrist_pose_ref","q_ref")}
B=LoadedContactBonus(G,ref,1.,4.); req=B.required.numpy(); np.savez(W+"tmp/m2/required.npz",required=req,near=B.nearest(ref["hand_points_ref"],ref["object_pose_ref"]).numpy())
n="Lth Lin Lmi Lri Lli Rth Rin Rmi Rri Rli".split(); print("frames",req.shape,"fingers asked per hand",req.sum(-1).mean(0).round(2)); print("share of frames asked",dict(zip(n,req.mean(0).ravel().round(2))))
for k in (355,365,375,385,395,405,415,425): print("%.1f s asked:"%(k/50),[x for x,r in zip(n,req[k].ravel()) if r])
os.chdir(W+"tmp/m3/a"); sys.path.insert(0,"."); src=open(W+'tmp/m2/phase46.py').read(); ns={}; exec(src[:src.index('def paths')],ns); C,g,IR,sym=ns['C'],ns['g'],ns['IR'],ns['sym']
q7=lambda M: np.r_[M[:3,3],Rot.from_matrix(M[:3,:3]).as_quat()]; T=torch.as_tensor; f32=lambda a:T(np.asarray(a),dtype=torch.float32); cor=json.load(open(W+"tmp/flip/runs/pose_input.json"))["correction"]; Zr=np.radians(cor["zero_deg"])
def score(q,cmd,wrist,block,fr,D):
    B.depth=D/1000; s=NS(object_pose=f32(block),wrist_pose=f32(wrist)); s.hand_points=G.landmarks(f32(q),s.wrist_pose); p=B.pressing(s,f32(cmd)).numpy(); return p,(req[fr]*p).sum(-1)/np.maximum(req[fr].sum(-1),1)
def robot(r):
    run=Path(W+"tmp/flip/runs/"+r); t0=json.loads((run/"meta.json").read_text())["t0"]; P=np.load(run/"poses.npy"); P=P[P[:,0]!=0]; t=P[:,0]/1e9; st=(np.load(run/"stamps.npy")[:700,0]-t0)/1e9; J=np.load(run/"joints.npy")[:700]; U=np.load(run/"cmd.npy")[:700,14:54]; w=np.load(run/"wrist.npy")[:700].reshape(-1,2,7)
    x=[g.reference_camera@C.mat(p) for p in P[:,2:]]; s=min(sym,key=lambda s:C.angle((IR[0]@x[8]@s)[:3,:3])); return J[:,14:]+Zr,U+Zr,w,np.stack([q7(x[min(i,len(x)-1)]@s) for i in np.searchsorted(t,st)])
def sim(f):
    D=os.path.dirname(f); z=np.load(f); h=z["hands"][:700]; c=z["cube"][:700]; tr=np.load(D+"/truth.npy")[:700]; M=[C.mat(p) for p in c]; s=min(sym,key=lambda s:C.angle((IR[0]@M[5]@s)[:3,:3])); return tr[:,:40],tr[:,:40]+h[:,:40]-h[:,40:80],tr[:,40:54].reshape(-1,2,7),np.stack([q7(m@s) for m in M])
R=[robot(r) for r in "20261225T131022 20261225T131221 20261225T131343 20261225T131457 20261225T131628 20261225T131755".split()]; S={}
for X in ("fc_46000","k4_15000","s_39000","k6_18000"): S[X]=[sim(f) for f in sorted(glob.glob(W+f"code/artifacts/cube_new1/sim2sim/my_mj?_*/{X}__*/hands.npz"))[::8] if len(np.load(f)["cube"])>=700 and os.path.exists(os.path.dirname(f)+"/truth.npy")]
fr=np.arange(1,701).clip(0,len(req)-1)
for D in (3.,5.):
    print("DEPTH",D,"mean share of the wanted press, left / right hand, whole run | 7.0-8.4 s | 3.6-5 s")
    for tag,x in [("robot fc_46000",R)]+[("sim "+k,v) for k,v in S.items()]:
        if not x: continue
        a=np.stack([score(*y,fr,D)[1] for y in x]); print("  %-16s n %2d"%(tag,len(x)),a.mean((0,1)).round(2),a[:,350:420].mean((0,1)).round(2),a[:,180:250].mean((0,1)).round(2))
near=np.stack([B.nearest(G.landmarks(f32(y[0]),f32(y[2])),f32(y[3])).numpy() for y in R]); ns_=np.stack([B.nearest(G.landmarks(f32(y[0]),f32(y[2])),f32(y[3])).numpy() for y in S["fc_46000"]])
print("share of asked fingers at the surface (landmark < 10 mm): robot",round(float((near<.01)[:,req[fr]>0].mean()),2),"sim",round(float((ns_<.01)[:,req[fr]>0].mean()),2))
