# why the index tip is 8-13 mm low/late on the robot at 7.1-7.7 s with the same finger angles: right wrist against the reference, commanded (joint command through the same model) and real, robot runs and simulation
import os,sys; os.environ.setdefault("MUJOCO_GL","egl"); sys.argv=["x","none"]
import numpy as np
s=open("/DATA/dexgym/wristobs/tmp/m2/liftvid.py").read(); exec(s[:s.index('if __name__')])
R="20261225T131022 20261225T131221 20261225T131343 20261225T131457 20261225T131628 20261225T131755".split(); hg2=[g for g in sub[1] if (mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,g) or "").startswith("r_finger2_")]; WRR=[wr@C.mat(p) for p in np.asarray(b.d["wrist_ref"])[:,1]]
def fk(a,q,o): d.qpos[adr]=np.r_[a,q]; mj.mj_kinematics(m,d); X=np.eye(4); X[:3,:3]=d.xmat[wb[1]].reshape(3,3); X[:3,3]=d.xpos[wb[1]]+o; return X,d.geom_xpos[hg2[-1]]+o
def series(S,cmd):
    a,q,M,o=S; out=[]
    for k in range(340,392):
        X,t=fk(a[k],q[k],o[1]); Y,u=((wr if FR else np.eye(4))@C.mat(cmd[k][7:14]),t) if ROB else fk(cmd[k][:14],q[k],o[1]); r=max(0,k-9); T=WRR[r]; B=np.linalg.inv(RF[k])[:3,:3]
        e=lambda Z:np.r_[B@(Z[:3,3]-T[:3,3])*1000,B@Rot.from_matrix(Z[:3,:3]@T[:3,:3].T).as_rotvec(degrees=True)]
        out.append(np.r_[e(X),e(Y),B@(t-u)*1000])
    return np.array(out)
rr=[]; ROB=1; c=np.load(Path(W+'flip/runs/'+R[0])/'cmd.npy'); print('cmd wrist raw',c[350,:14].round(3)); X=fk(*[v[350] for v in rob(R[0])[:2]],off[1])[0]; FR=np.linalg.norm((wr@C.mat(c[350][7:14]))[:3,3]-X[:3,3])<np.linalg.norm(c[350][7:10]-X[:3,3]); print('in reference frame',FR,'distance to real wrist mm',1e3*np.linalg.norm(((wr if FR else np.eye(4))@C.mat(c[350][7:14]))[:3,3]-X[:3,3]))
for r in R:
    c=np.load(Path(W+"flip/runs/"+r)/"cmd.npy"); rr.append(series(rob(r),c[:700]))
ROB=0; fs=sorted(glob.glob(WW+"code/artifacts/cube_new1/sim2sim/my_mjw_*/fc_46000__*/hands.npz"))[:20]; ss=[]
for f in fs:
    A=np.load(os.path.dirname(f)+"/arms.npy"); n=len(np.load(f)["cube"]); k0=np.linspace(0,len(A)-1,n+1).astype(int)[1:]; ss.append(series(simu(f),A[k0][:,:14]))
print("arms.npy columns",A.shape); L=["x below","y far","z right","rot x","rot y","rot z"]
for nm,c0 in (("REAL wrist minus reference (block axes, mm / deg)",0),("COMMANDED wrist minus reference",6)):
    print(nm)
    for k in range(350,388,5):
        print("%.1f"%(k/50),[x[k-340,c0:c0+6].round(0).astype(int).tolist() for x in rr],"| sim 5/50/95",np.percentile([x[k-340,c0:c0+6] for x in ss],(5,50,95),axis=0).round(0).astype(int).tolist())

print("REAL minus COMMANDED wrist (how far the arm is behind), block axes")
for k in range(350,388,5): print("%.1f"%(k/50),[(x[k-340,:6]-x[k-340,6:12]).round(0).astype(int).tolist() for x in rr],"|",np.percentile([x[k-340,:6]-x[k-340,6:12] for x in ss],(5,50,95),axis=0).round(0).astype(int).tolist())
