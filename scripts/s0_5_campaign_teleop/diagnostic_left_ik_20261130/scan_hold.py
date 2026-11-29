"""Bounded same-TCP SE(3) alternate-branch search for the full left-only HOLD cohort."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from dexgym.tasks.direct.wholebody_s05.p02.model import COUPLING_LIMIT
from hold_common import left_only,roots,rows_of
from probe import Probe
from reprocess_sdk_hand_zero import load_json
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import write_json
from swept_live_guard import SIGNED_SHA,verified_robot

def robot_model(d):
    assets=load_json(d/"dexgym/docs/s0-5/campaign/evidence/dcr009-stage-two/model_frame_receipt.json")["model_identity"]["signed"]
    return verified_robot(d/"dexgym/source/dexgym/assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml",SIGNED_SHA,assets)

def metrics(p,q,t):
    from scipy.spatial.transform import Rotation
    f=p.fk(0,q)
    return (np.linalg.norm(f[:3,3]-t[:3,3])*1000.,
        np.rad2deg(Rotation.from_matrix(t[:3,:3].T@f[:3,:3]).magnitude()))

def legal_ranges(p,robot):
    m=np.deg2rad(5.)
    pl=np.maximum(p.hard[0]+m,p.profile.solution_lower)
    ph=np.minimum(p.hard[1]-m,p.profile.solution_upper)
    p.soft=(np.maximum(pl,robot.bounds[:7,0]),np.minimum(ph,robot.bounds[:7,1]))
    left=robot.coupling[np.any(robot.coupling[:,:7],axis=1)]
    if not np.all(left[:,7:]==0):
        raise ValueError("Expected left/right-independent model coupling rows")
    return left[:,:7]

def get_solutions(p,robot,coupling,pose,q,home,step,prev_angle=None):
    low,high=robot.bounds[:7].T
    raw=p.enumerate(0,pose,q,step_deg=step,prev_angle=prev_angle)
    def qualified(all_solutions):
        hard=[s for s in all_solutions if (s.q>=low).all() and (s.q<=high).all()
              and (coupling@s.q<=COUPLING_LIMIT).all()]
        return hard,[s for s in hard if s.profile_ok]
    hard,soft=qualified(raw)
    if not soft and not np.array_equal(q,home):
        raw+=p.enumerate(0,pose,home,step_deg=step)
        hard,soft=qualified(raw)
    return hard,soft

if __name__=="__main__":
    D,Z,X,O=map(Path,sys.argv[1:5])
    name=sys.argv[5]
    root=next(x for x in roots(Z) if x["root"]==name)
    a,meta=rows_of(root)
    mask=left_only(a,meta)
    row=np.flatnonzero(mask)
    probe=Probe(X)
    robot=robot_model(D)
    coupled=legal_ranges(probe,robot)
    signed_home=np.asarray(meta["signed_home_q"],dtype=float)[:7]
    probe_home=probe.fk(0,signed_home)
    hp,sp=get_solutions(probe,robot,coupled,probe_home,signed_home,signed_home,3)
    if not hp or not sp:
        raise ValueError("Same-SDK exact-pose positive control failed")
    ns=len(row)
    hits=np.zeros((ns,2),bool)
    aq=np.zeros((ns,7))
    distance=np.full(ns,np.nan)
    errs=np.full((ns,2),np.nan)
    for j,i in enumerate(row):
        t=a["native_marvin_tcp_target"][i,0]
        q=a["q_nominal"][i,:7].astype(float)
        h,s=get_solutions(probe,robot,coupled,t,q,signed_home,3)
        hits[j]=bool(h),bool(s)
        opts=s or h
        if opts:
            sol=min(opts,key=lambda x:np.max(np.abs(x.q-q)))
            aq[j]=sol.q
            distance[j]=np.max(np.abs(np.rad2deg(sol.q-q)))
            errs[j]=sol.pos_mm,sol.rot_deg
    native=a["native_marvin_safety_code"][row,0]
    split={}
    for k in sorted(set(native)):
        good=native==k
        only=hits[good]
        split[str(k)]={"count":int(good.sum()),"exact_hard_and_coupling":int(only[:,0].sum()),
            "exact_5deg":int(only[:,1].sum()),"hard_only":int((only[:,0]&~only[:,1]).sum()),
            "no_exact_witness":int((~only[:,0]).sum())}
    hold_dir=O/name.removeprefix("capture:")
    hold_dir.mkdir(exist_ok=True)
    np.savez(hold_dir/"static.npz",row=row,tick_ns=a["tick_ns"][row],code=native,exact_hard=hits[:,0],
        exact_5=hits[:,1],min_seed_delta_deg=distance,exact_options_q=aq,fk_error=errs)
    write_json(hold_dir/"static.json",{"root":name,"source":root["manifests"]["native"],"cases":split,
        "step_deg":3,"fk_position_tolerance_mm":probe.profile.fk_position_tolerance_m*1000,
        "fk_orientation_tolerance_deg":np.rad2deg(probe.profile.fk_orientation_tolerance_rad),
        "positive_home_hard_and_soft_counts":[len(hp),len(sp)],
        "arm5_lower_deg":np.rad2deg(probe.soft[0]).tolist(),"arm5_upper_deg":np.rad2deg(probe.soft[1]).tolist()})
    print(name,split,flush=True)

