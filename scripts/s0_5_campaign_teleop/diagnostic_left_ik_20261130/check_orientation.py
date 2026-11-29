"""Check a frozen sparse subset of negative cases with independent SDK-FK optimization."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from dexgym.tasks.direct.wholebody_s05.p02.model import COUPLING_LIMIT
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import write_json
from hold_common import roots,rows_of
from probe import Probe
from reprocess_sdk_hand_zero import load_json
from scan_hold import legal_ranges,metrics,robot_model

D,Z,X,O=map(Path,sys.argv[1:5])
p=Probe(X)
robot=robot_model(D)
g=legal_ranges(p,robot)
lo,hi=p.soft
w=np.random.default_rng(20261129).uniform(.10,.90,size=(8,7))
random=lo+(hi-lo)*w
out=[]
for clip in load_json(O/"clip-plan.json")["clips"]:
 if clip["name"] not in ("C","D"):
    continue
 root=next(r for r in roots(Z) if r["root"]==clip["root"])
 a,m=rows_of(root)
 home=np.asarray(m["signed_home_q"])[:7]
 for j in np.linspace(clip["first"],clip["end_exclusive"]-1,5,dtype=int):
    t=a["native_marvin_tcp_target"][j,0].astype(float)
    def xyz(q):
        return (p.fk(0,q)[:3,3]-t[:3,3])*1000
    def full(q):
        f=p.fk(0,q)
        return np.r_[(f[:3,3]-t[:3,3])*1000,Rotation.from_matrix(t[:3,:3].T@f[:3,:3]).as_rotvec()*140]
    tol=p.profile.fk_position_tolerance_m*1000
    rot=np.rad2deg(p.profile.fk_orientation_tolerance_rad)
    pos=[]
    poses=[]
    for seed in np.vstack([a["q_nominal"][j,:7],home,random]):
        q=np.clip(seed,lo+1e-8,hi-1e-8)
        for task,results in ((xyz,pos),(full,poses)):
            ans=least_squares(task,q,bounds=(lo,hi),max_nfev=90,ftol=5e-8,xtol=5e-8,gtol=5e-8,diff_step=1e-6).x
            if (g@ans<=COUPLING_LIMIT).all(): results.append(metrics(p,ans,t))
    pos_pass=[z for z in pos if z[0]<=tol]
    both_pass=[z for z in poses if z[0]<=tol and z[1]<=rot]
    out.append({"clip":clip["name"],"time_s":float(a["tick_ns"][j])*1e-9,
        "position_only_witness":bool(pos_pass),"same_pose_alternative_numeric_witness":bool(both_pass),
        "smallest_position_error_mm":min((z[0] for z in pos),default=None),
        "min_orientation_deg_among_position_only_witnesses":min((z[1] for z in pos_pass),default=None),
        "best_found_full_position_rotation_mm_deg":min(poses,key=lambda z:z[0]**2+(2.44*z[1])**2,default=None)})
write_json(O/"orientation-diagnostic.json",{"scope":"STATIC_ONLY, original TCP XYZ; the full check also retains the same target rotation. Non-exhaustive local optimization; no relaxed target was simulated.",
    "tolerance_mm":tol,"tolerance_deg":rot,"rows":out})
for v in out:print(v,flush=True)

