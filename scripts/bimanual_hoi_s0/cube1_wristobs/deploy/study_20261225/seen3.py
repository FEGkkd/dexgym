# did the policy itself see a jump when the localizer swapped the ends (3.2 s)?  seen.npy = block in each wrist as given to the network
import numpy as np,sys; from scipy.spatial.transform import Rotation as R
F="/DATA/dexgym/wristobs/tmp/flip/runs/"
for r in sys.argv[1:]:
    s=np.load(F+r+"/seen.npy"); n=int((np.load(F+r+"/info.npy")[:,0]>0).sum()); print(r,s.shape,end=" "); s=s[:n].reshape(n,-1)
    print("columns",s.shape[1],end=" "); x=s[:,:14].reshape(n,2,7) if s.shape[1]>=14 else None
    if x is None: print(); continue
    for h in range(2):
        q=x[:,h,3:]; ok=np.linalg.norm(q,axis=1)>.5; q=np.where(ok[:,None],q,[0,0,0,1]); d=np.degrees((R.from_quat(q[1:])*R.from_quat(q[:-1]).inv()).magnitude()); k=np.argsort(-d)[:4]; print("hand",h,"largest steps deg",[(round((i+1)*.02,2),round(float(d[i]),0)) for i in k],end=" | ")
    print()
