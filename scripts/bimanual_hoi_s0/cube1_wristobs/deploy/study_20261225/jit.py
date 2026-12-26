# jit.py: step-to-step jitter of finger readings, speeds, commands and actions on the robot, against what the training adds (0.57 deg noise per reading, 0.05 rad/s) and against the two-arm exam
import numpy as np,glob,json
W="/DATA/dexgym/wristobs/"; F=W+"tmp/flip/runs/"; r2=np.degrees
def hf(x): d=x[2:]-2*x[1:-1]+x[:-2]; return np.median(np.abs(d),0)/.6745/np.sqrt(6)   # white-noise size from the second difference
for nm,L in (("fc46","20261225T130456 20261225T130646 20261225T131022 20261225T131457"),("k8","20261225T190302 20261225T190409 20261225T193152")):
    for r in L.split():
        try: j=np.load(F+r+"/joints.npy"); c=np.load(F+r+"/cmd.npy"); q=np.load(F+r+"/qd.npy"); a=np.load(F+r+"/action.npy")
        except Exception as e: print(r,type(e).__name__); continue
        n=min(len(j),len(c),len(q)); print(nm,r,j.shape,c.shape,q.shape,a.shape,end=" ")
        J=j[:,-40:] if j.shape[1]>=40 else j; C=c[:,-40:]; w=slice(100,min(700,n))
        s=np.median(np.abs(np.diff(C[w],axis=0)),0); print("| readings noise deg med %.3f max %.3f | command noise med %.3f max %.3f | command step mean %.2f deg | reading step mean %.2f | speed noise rad/s %.3f"%(np.median(r2(hf(J[w]))),r2(hf(J[w])).max(),np.median(r2(hf(C[w]))),r2(hf(C[w])).max(),r2(np.abs(np.diff(C[w],axis=0))).mean(),r2(np.abs(np.diff(J[w],axis=0))).mean(),np.median(hf(q[w][:,-40:]))))
B=W+"code/artifacts/cube_new1/sim2sim/"
for p,g in (("fc46",B+"my_mjs_fc_46000/fc_46000__*/hands.npz"),("k8",B+"my_mjs_k8_22000/k8_22000__*/hands.npz")):
    fs=sorted(glob.glob(g))[:12]; print(p,len(fs)); 
    if fs: z=np.load(fs[0]); print({k:z[k].shape for k in z.files})
