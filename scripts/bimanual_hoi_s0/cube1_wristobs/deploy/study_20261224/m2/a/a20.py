# per run: rotation (deg) and height (mm) between the simulated block under the robot's own commands and the recorded block after release at control T; median and range over conditions
import sys; sys.path.insert(0,"."); import numpy as np, glob; from scipy.spatial.transform import Rotation as R; from collections import defaultdict
T=int(sys.argv[1]); S_="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"; D=defaultdict(list); ds=(15,30,45,60)
for g in sys.argv[2:]:
    for d in glob.glob(S_+g+"/*/hands.npz"):
        n=d.split("/")[-2]; l=n[-1]; s=np.load(d)["cube"]; q=np.load(f"rep/{l}_cube.npy")
        if len(s)>T+max(ds) and len(q)>T+max(ds)+2: D[l].append([[np.degrees((R.from_quat(s[T+k,3:7]).inv()*R.from_quat(q[T+k+2,3:7])).magnitude()),1e3*(s[T+k,2]-q[T+k+2,2])] for k in ds])
for l in "GHUVLPXY":
    if D[l]: x=np.array(D[l]); print(l,dict(G="130614",H="130909",U="175227",V="175429",L="163822",P="164458",X="172811",Y="173151")[l],"n",len(x),"deg apart at +0.3 0.6 0.9 1.2 s:"," ".join("%.0f (%.0f-%.0f)"%(np.median(x[:,i,0]),x[:,i,0].min(),x[:,i,0].max()) for i in range(4)),"| sim lower by mm"," ".join("%.0f"%-np.median(x[:,i,1]) for i in range(4)))
