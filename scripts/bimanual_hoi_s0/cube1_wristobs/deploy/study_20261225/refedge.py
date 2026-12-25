import numpy as np,sys
from scipy.spatial.transform import Rotation as Q
H=np.array([49.95,49.95,99.87])/2000
for f in sys.argv[1:]:
    z=np.load(f,allow_pickle=True); o=z["object_pose_ref"].astype(float); T=len(o)
    for what in ("robot_tip_positions_w","human_keypoints_w"):
        h=z[what].astype(float); h=h[:,:,[4,8,12,16,20]] if h.shape[2]==21 else h
        R=Q.from_quat(np.roll(o[:,3:],-1,1)).as_matrix(); L=np.einsum("tji,tsnj->tsni",R,h-o[:,None,None,:3]); i=H-np.abs(L); m=i.min(-1); d=np.where(m>0,-m,np.linalg.norm(np.clip(-i,0,None),axis=-1))*1e3; e=np.clip(np.sort(i,-1)[...,1],0,None)*1e3; c=d<12
        s=slice(int(.70*T),int(.82*T)); print(f.split("/")[-4][:9],what[:9],"tips at the block %.1f | within 4 mm of an edge %.0f %% | median way %.1f mm | 10-11.4 s: %.0f %% %.1f mm"%(c.sum((1,2)).mean(),100*(e[c]<4).mean(),np.median(e[c]),100*(e[s][c[s]]<4).mean(),np.median(e[s][c[s]])),"| at/edge%/way per finger"," ".join("%.0f/%.0f/%.0f"%(100*c[:,a,k].mean(),100*(e[:,a,k][c[:,a,k]]<4).mean(),np.median(e[:,a,k][c[:,a,k]])) for a in (0,1) for k in range(5) if c[:,a,k].any()))
