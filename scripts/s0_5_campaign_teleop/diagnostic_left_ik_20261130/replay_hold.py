"""Paired, fixed-target diagnostic with archived pre-HOLD physical state."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
import torch
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha,write_json
from hold_common import roots,rows_of,left_only
from probe import Probe
from reprocess_sdk_hand_zero import load_json
from scan_hold import get_solutions,legal_ranges,metrics,robot_model
from screen_causal_rmb_physics import MAX_STEP_RAD,TICK_NS,Reason,output_arrays
from screen_rmb_submillimeter import SubmillimeterScreen
from sdk_hand_zero_projection import HandZeroProjection

def state_screen(robot,a,start,d=None):
    screen=SubmillimeterScreen(robot,sampled_clearance_m=0.)
    q0=a["q_actual"][start-1].astype(float)
    qd0=a["qd_actual"][start-1].astype(float)
    f0=a["q_servo_target"][start-1].astype(float)
    assert a["physical_valid"][start-1] and a["physical_substeps"][start-1]==10
    screen.servo.reset(torch.tensor([0]),torch.from_numpy(q0[None]),torch.from_numpy(qd0[None]))
    screen.servo.filtered[0]=f0
    screen.last_q=a["q_issued"][start-1].astype(float)
    screen.last_tick=int(a["tick_ns"][start-1])
    screen.last_segment=(int(a["generation"][start-1]),int(a["segment"][start-1]))
    return screen,q0

def nominal_valid(screen,q):
    if not bool(screen.guard.positions_valid(torch.from_numpy(q[None]))[0]):
        return False
    gap=screen.guard.sweep.pose_gap(q)
    if not np.isfinite(gap) or gap<screen.sampled_clearance_m:
        return False
    screen.robot.set(q,contacts=True)
    return not any(contact.dist < -1e-9 for contact in screen.robot.data.contact)

def choose(probe,robot,coupling,screen,pose,fixed,home):
    prior=screen.last_q[:7].copy()
    h,options=get_solutions(probe,robot,coupling,pose,prior,home,1)
    soft_low,soft_high=probe.soft
    options=sorted(options,key=lambda x:(np.max(np.abs(x.q-prior)),np.linalg.norm(x.q-prior)))
    observed=set()
    for opt in options:
        qgoal=opt.q
        key=tuple(np.round(qgoal,5))
        if key in observed:
            continue
        observed.add(key)
        if len(observed)>12:
            break
        residual=qgoal-prior
        max_step=MAX_STEP_RAD[:7]*.96
        alpha=min(1.,1./max(1.,float(np.max(np.abs(residual)/max_step))))
        q=fixed.copy()
        q[:7]=prior+alpha*residual
        if np.any(q[:7]<soft_low-1e-10) or np.any(q[:7]>soft_high+1e-10):
            continue
        if nominal_valid(screen,q):
            return q,"ALTERNATE_EXACT" if alpha==1 else "ALTERNATE_RATE_LIMITED",len(options)>0
    q=fixed.copy()
    q[:7]=prior
    return q,"ALTERNATE_WHOLE_BODY_BLOCKED" if options else "NO_LEGAL_EXACT_BRANCH",bool(options)

def replay(probe,robot,coupling,a,goal,fixed,eligible,home,start,kind):
    n=len(goal)
    screen,q0=state_screen(robot,a,start)
    src={k:a[k][start:start+n] for k in ("tick_ns","joint_valid","start_active","generation","segment")}
    src["nominal_valid"]=eligible.copy()
    src["q_nominal"]=fixed.copy()
    out=output_arrays(src["tick_ns"])
    reason=np.full(n,-1,int)
    mode=np.full(n,"NOT_EXECUTED",dtype="<U40")
    exact=np.zeros(n,bool)
    err=np.full((n,2),np.nan)
    issued=np.zeros((n,54),dtype=float)
    for i in range(n):
        if not eligible[i]:
            mode[i]="SHARED_HAND_PROJECTION_FAILED"
            break
        q=fixed[i].copy()
        if kind=="alternate":
            q,mode[i],exact[i]=choose(probe,robot,coupling,screen,goal[i,0],q,home)
        else:
            mode[i]="ORIGINAL_LEFT_HOLD"
        src["q_nominal"][i]=q
        issued[i]=q
        delta=int(src["tick_ns"][i])-screen.last_tick-TICK_NS
        if abs(delta)>1000:
            raise ValueError("Unexpected source time gap")
        if delta:
            screen.last_tick=int(src["tick_ns"][i])-TICK_NS
        rc=screen.run_row(src,i,out)
        reason[i]=int(rc)
        if out["reset_boundary"][i]:
            raise ValueError("Unexpected reset inside recorded window")
        if out["physical_substeps"][i]:
            err[i]=metrics(probe,out["q_actual"][i,:7],goal[i,0])
        if rc!=Reason.COMPLETE:
            break
    tracked=out["physical_valid"] & (err[:,0]<=10.) & (err[:,1]<=5.)
    live_alt=np.isin(mode,("ALTERNATE_EXACT","ALTERNATE_RATE_LIMITED"))
    return {"reason":reason,"mode":mode,"error":err,"complete":out["physical_valid"],
            "substeps":out["physical_substeps"],"substep_mask":out["substep_observed"],
            "measured":out["q_actual"],"substep_q":out["q_substep"],"initial_q":q0,"issued":issued,
            "track":tracked,"matched_alternate":tracked & live_alt,"exact_witness":exact}

def compact(v):
    reason=Counter(Reason(int(x)).name if x>=0 else "NOT_EXECUTED" for x in v["reason"])
    ok=v["complete"]
    modes=Counter(v["mode"].tolist())
    if ok.any():
        error=np.percentile(v["error"][ok],[50,95],axis=0).tolist()
    else:
        error=None
    return {"complete":int(ok.sum()),"tracking_10mm_5deg":int(v["track"].sum()),
            "tracking_with_alternate_branch":int(v["matched_alternate"].sum()),
            "exact_witness_rows_from_current_state":int(v["exact_witness"].sum()),
            "modes":dict(modes),"reasons":dict(reason),
            "observed_substeps":int(v["substeps"].sum()),"physical_error_p50_p95_mm_deg":error}

def run_clip(D,Z,X,O,item):
    root=next(r for r in roots(Z) if r["root"]==item["root"])
    readers={"native":("tick_ns","root_tick_index","q_nominal","q_nominal_mask","generation","segment",
               "joint_valid","start_active","native_status","native_marvin_safety_code","native_marvin_tcp_target",
               "native_marvin_tcp_target_mask"),
             "reference":("wrist_reach_allowed",),
             "physical":("tick_ns","physical_valid","history_valid","reason","q_actual","qd_actual",
                         "q_issued","q_servo_target","physical_substeps")}
    a,m=rows_of(root,readers)
    s,e=item["first"],item["end_exclusive"]
    assert a["physical_valid"][s-1] and left_only(a,m)[s:e].all()
    tick=a["tick_ns"][s:e]
    assert len(tick)==item["ticks"] and (a["generation"][s-1:e]==a["generation"][s-1]).all()
    assert (a["segment"][s-1:e]==a["segment"][s-1]).all()
    probe=Probe(X)
    robot=robot_model(D)
    coupling=legal_ranges(probe,robot)
    home=np.asarray(m["signed_home_q"],dtype=float)[:7]
    fixed=a["q_nominal"][s:e].astype(float)
    hand=HandZeroProjection(robot)
    shared_ok=np.zeros(len(fixed),bool)
    proj_status=[]
    warm=[]
    for i,q in enumerate(fixed.copy()):
        ans,md=hand.project(q.astype(np.float32),warm_starts=tuple(reversed(warm[-5:])))
        proj_status.append(md["status"])
        if ans is not None:
            np.testing.assert_array_equal(ans[:14],q[:14])
            fixed[i,14:]=ans[14:]
            warm.append(ans.astype(float)-q)
            shared_ok[i]=True
        else:
            warm.clear()
    goal=a["native_marvin_tcp_target"][s:e]
    old=replay(probe,robot,coupling,a,goal,fixed,shared_ok,home,s,"held")
    alt=replay(probe,robot,coupling,a,goal,fixed,shared_ok,home,s,"alternate")
    np.testing.assert_array_equal(old["initial_q"],alt["initial_q"])
    both_attempted=(old["reason"]>=0)&(alt["reason"]>=0)
    np.testing.assert_array_equal(old["issued"][both_attempted,7:],alt["issued"][both_attempted,7:])
    bounds=probe.soft
    changed=np.isin(alt["mode"],("ALTERNATE_EXACT","ALTERNATE_RATE_LIMITED"))
    if changed.any():
        assert (alt["issued"][changed,:7]>=bounds[0]-1e-9).all()
        assert (alt["issued"][changed,:7]<=bounds[1]+1e-9).all()
    adopted_only=alt["matched_alternate"]&~old["track"]
    matched_active=alt["matched_alternate"] & old["complete"]
    frames=np.asarray(m["calibration"]["native_frames"])
    goals=frames[1:3]@goal
    path=O/(item["name"]+".npz")
    np.savez(path,tick_ns=tick,world_goal=goals,static_q=fixed,source_tick=a["root_tick_index"][s:e],
             recovered=adopted_only,**{f"{lane}_{k}":v for lane,bank in (("held",old),("alt",alt)) for k,v in bank.items()})
    result={**item,"time_s":(tick[[0,-1]]*1e-9).tolist(),"present_original_cohort_completed":int(a["physical_valid"][s:e].sum()),
        "source_ref_sha256":root["manifests"]["native"]["sha256"],
        "init_source":"Identical archived preceding actual q, qd, servo target and last-issued command.",
        "left_target_unchanged":True,"other_47_commands_equal_in_pair":True,
        "held":compact(old),"alternate":compact(alt),"tracking_recovered_vs_hold":int(adopted_only.sum()),
        "tracking_recovered_with_both_physically_complete":int((adopted_only&matched_active).sum()),
        "shared_hand_status":dict(Counter(proj_status)),"arrays_sha256":file_sha(path)}
    write_json(O/(item["name"]+".json"),result)
    print(item["name"],compact(old),compact(alt),"recovered",int(adopted_only.sum()),flush=True)

if __name__=="__main__":
    D,Z,X,O=map(Path,sys.argv[1:5])
    torch.set_num_threads(1)
    item=next(i for i in load_json(O/"clip-plan.json")["clips"] if i["name"]==sys.argv[5])
    run_clip(D,Z,X,O,item)

