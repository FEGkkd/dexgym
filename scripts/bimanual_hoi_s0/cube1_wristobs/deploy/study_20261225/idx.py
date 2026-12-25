# right index finger (joints 24-27) and wrist around its way round the lower edge, 7.0-7.9 s: command, reading, per robot run and simulated hands (fc_46000), and height of the block's right lower far edge against the index tip
import os,sys; os.environ.setdefault("MUJOCO_GL","egl"); sys.argv=["x","none"]
import numpy as np
s=open("/DATA/dexgym/wristobs/tmp/m2/liftvid.py").read(); exec(s[:s.index('if __name__')])
R="20261225T131022 20261225T131221 20261225T131343 20261225T131457 20261225T131628 20261225T131755".split()
def rb(r):
    run=Path(W+"flip/runs/"+r); c=np.load(run/"cmd.npy"); return rob(r),c
fs=sorted(glob.glob(WW+"code/artifacts/cube_new1/sim2sim/my_mjw_*/fc_46000__*/hands.npz"))[:24]; z=np.load(fs[0]); print({k:z[k].shape for k in z.files}, np.load(Path(W+"flip/runs/"+R[0])/"cmd.npy").shape)
hg2=[g for g in sub[1] if (mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,g) or "").startswith("r_finger2_")]
def tip(S,k):
    a,q,M,o=S; d.qpos[adr]=np.r_[a[k],q[k]]; mj.mj_kinematics(m,d); p=d.geom_xpos[hg2[-1]]+o[1]; return p*1000, (M[k][:3,:3].T@(p-M[k][:3,3]))*1000, (np.linalg.inv(RF[k])@np.r_[p,1])[:3]*1000
rr=[rb(r) for r in R]; ss=[simu(f) for f in fs]; kk=[355,360,365,370,375,380,385]
print("reading of joints 24-27, deg: runs 1..6 | sim median")
for k in kk: print("%.1f"%(k/50),[np.degrees(x[0][1][k,24:28]).round(0).astype(int).tolist() for x in rr],"|",np.median([np.degrees(s[1][k,24:28]) for s in ss],0).round(0).astype(int).tolist())
if rr[0][1].shape[1]>=54:
    print("command 24-27")
    for k in kk: print("%.1f"%(k/50),[np.degrees(x[1][k,-16:-12]).round(0).astype(int).tolist() for x in rr],"|",np.median([np.degrees(np.load(f)["hands"][k,24:28]) for f in fs],0).round(0).astype(int).tolist())
print("index tip in the REFERENCE block frame (x + = below, y + = far side, z), mm")
for k in kk: print("%.1f"%(k/50),[tip(x[0],k)[2].round(0).astype(int).tolist() for x in rr],"|",np.percentile([tip(s,k)[2] for s in ss],(5,50,95),axis=0).round(0).astype(int).tolist())
print("index tip in the REAL block frame, mm")
for k in kk: print("%.1f"%(k/50),[tip(x[0],k)[1].round(0).astype(int).tolist() for x in rr],"|",np.percentile([tip(s,k)[1] for s in ss],(5,50,95),axis=0).round(0).astype(int).tolist())
