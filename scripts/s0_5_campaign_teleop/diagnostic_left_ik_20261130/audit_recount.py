"""Recount the accepted candidate from on-disk MuJoCo evidence and original tick identities."""
from collections import Counter
import csv
import gzip
import subprocess
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha,write_json
from reprocess_sdk_hand_zero import load_json,verified_manifest
from screen_causal_rmb_physics import read_arrays,Reason
from screen_margin5 import ReachStop

Z,D,X=map(Path,sys.argv[1:4])
t=perf_counter()
plan=load_json(Z/"cohort-plan.json")
parent=Path(plan["parent"])
if file_sha(parent)!=plan["parent_sha256"] or (Z/"replay.exit").read_text().strip()!="0":
    raise ValueError("Prior evidence or completed replay identity differs")
assert len(plan["jobs"])==32
reasons={int(r):r.name for grp in (Reason,ReachStop) for r in grp}
phase={split:{"roots":[],"counts":Counter(),"reasons":Counter(),"nominal_groups":Counter(),"nominal_safety_pairs":Counter()}
       for split in ("Train","Validation")}
per_tick=Z/"candidate-tick-ledger.csv.gz"
with gzip.open(per_tick,"wt",encoding="utf-8",newline="") as f:
    writer=csv.writer(f)
    writer.writerow(["split","root","root_tick_index","tick_ns","source_joint_valid","start_active",
        "left_reach_known","right_reach_known","left_excess_mm","right_excess_mm",
        "left_outside","right_outside","new_primary_outcome","observed_substeps","complete_54_dof",
        "five_frame_complete","old_complete","left_arm_native_status","right_arm_native_status",
        "left_hand_native_status","right_hand_native_status","left_arm_safety_code","right_arm_safety_code"])
    for job in plan["jobs"]:
        B=Path(job["directory"])
        root_record=load_json(B/"replay-receipt.json")
        refs=root_record["manifests"]
        op,old_native=verified_manifest(job["old_native"])
        lp,legacy_physical=verified_manifest(job["old_physical"])
        rp,reference=verified_manifest(refs["reference"])
        pp,physical=verified_manifest(refs["physical"])
        npth,native=verified_manifest(refs["native"])
        idx_path=Path(refs["candidate_index"]["path"])
        assert file_sha(idx_path)==refs["candidate_index"]["sha256"]
        indices=np.load(idx_path,allow_pickle=False)
        assert physical["candidate_manifest_sha256"]==refs["reference"]["sha256"]
        assert reference["parent_reference"]["sha256"]==refs["native"]["sha256"]
        assert native["start"]==old_native["start"]
        outcome=Counter()
        tally=Counter()
        kept,history_ids=[],[]
        for o,r,p,l,n in zip(old_native["partitions"],reference["partitions"],physical["partitions"],
                               legacy_physical["partitions"],native["partitions"],strict=True):
            assert all(y["source_manifest_sha256"]==o["source_manifest_sha256"] for y in (r,p,l,n))
            x=read_arrays(rp.parent,r,("root_tick_index","tick_ns","joint_valid","start_active","five_frame_candidate",
                "wrist_reach_known","wrist_out_of_reach","wrist_radial_bound_mm","wrist_radial_mm","wrist_reach_allowed",
                "native_before_reach_nominal_valid","nominal_valid","native_status","native_marvin_safety_code"))
            y=read_arrays(pp.parent,p,("tick_ns","reason","physical_valid","physical_substeps",
                "substep_observed","history_valid","clearance_substep_m","reset_boundary","physical_segment"))
            original=read_arrays(op.parent,o,("tick_ns","joint_valid","five_frame_candidate"))
            prior=read_arrays(lp.parent,l,("tick_ns","physical_valid"))
            for z in (y,original,prior): np.testing.assert_array_equal(z["tick_ns"],x["tick_ns"])
            for k in ("joint_valid","five_frame_candidate"): np.testing.assert_array_equal(x[k],original[k])
            known=x["wrist_reach_known"]
            outside=known & (x["wrist_radial_mm"]>x["wrist_radial_bound_mm"])
            np.testing.assert_array_equal(x["wrist_out_of_reach"],outside)
            admissible=x["joint_valid"] & x["start_active"] & known.all(1) & ~outside.any(1)
            done=y["physical_valid"]
            steps=y["physical_substeps"]
            hist=y["history_valid"] & original["five_frame_candidate"]
            np.testing.assert_array_equal(y["reason"]==Reason.COMPLETE,done)
            np.testing.assert_array_equal(steps,y["substep_observed"].sum(1))
            np.testing.assert_array_equal(y["reason"]==ReachStop.WRIST_OUTSIDE_ARM_REACH,
                                          x["joint_valid"]&x["start_active"]&outside.any(1))
            assert (steps[done]==10).all() and (y["clearance_substep_m"][done]>-.001).all()
            assert not np.any(steps[~admissible]) and not np.any(done&~x["nominal_valid"])
            names=[reasons[int(n)] for n in y["reason"]]
            outcome.update(names)
            kept.append(x["root_tick_index"][done])
            history_ids.append(x["root_tick_index"][hist])
            tally.update({"planned":len(done),"joint_valid":int(x["joint_valid"].sum()),
                "five_frame_candidate":int(x["five_frame_candidate"].sum()),
                "radial_admitted_after_input_and_start":int(admissible.sum()),"complete":int(done.sum()),
                "actual_substeps":int(steps.sum()),"any_physics_substep":int((steps>0).sum()),
                "old_complete":int(prior["physical_valid"].sum()),"five_frame_complete_from_frozen_candidates":int(hist.sum())})
            excess=x["wrist_radial_mm"]-x["wrist_radial_bound_mm"]
            writer.writerows((job["split"],job["root"],int(x["root_tick_index"][i]),int(ns),
                int(x["joint_valid"][i]),int(x["start_active"][i]),*map(int,known[i]),
                *(f"{excess[i,s]:.6f}" if known[i,s] else "" for s in (0,1)),*map(int,outside[i]),
                names[i],int(steps[i]),int(done[i]),int(hist[i]),int(prior["physical_valid"][i]),
                *map(int,x["native_status"][i]),*map(int,x["native_marvin_safety_code"][i]))
                for i,ns in enumerate(x["tick_ns"]))
        np.testing.assert_array_equal(np.concatenate(kept),indices["root_tick_index"])
        np.testing.assert_array_equal(np.concatenate(history_ids),indices["five_frame_root_tick_index"])
        if dict(outcome)!=root_record["failure_and_complete"] or any(root_record["counts"][k]!=v for k,v in tally.items()):
            raise ValueError(f"Independent row recount differs for {job['root']}")
        slot=phase[job["split"]]
        slot["roots"].append(root_record)
        slot["counts"].update(root_record["counts"])
        slot["reasons"].update(outcome)
        slot["nominal_groups"].update(root_record["nominal_unavailable_native_groups"])
        slot["nominal_safety_pairs"].update(root_record["nominal_unavailable_safety_pairs"])
tot=Counter()
failure=Counter()
nominal_groups=Counter()
nominal_safety=Counter()
all_roots=[]
for k,expected in (("Train",24),("Validation",8)):
    slot=phase[k]
    assert len(slot["roots"])==expected
    tot.update(slot["counts"])
    failure.update(slot["reasons"])
    nominal_groups.update(slot["nominal_groups"])
    nominal_safety.update(slot["nominal_safety_pairs"])
    all_roots.extend(slot["roots"])
assert tot["planned"]==116613 and tot["joint_valid"]==114532 and tot["five_frame_candidate"]==110796
assert sum(failure.values())==tot["planned"] and failure["COMPLETE"]==tot["complete"]
assert sum(r["partition_count"] for r in all_roots)==308
assert sum(nominal_groups.values())==failure["NOMINAL_UNAVAILABLE"]
assert sum(nominal_safety.values())==failure["NOMINAL_UNAVAILABLE"]
assert sum(r["counts"].get("validation28_pinned_control_rows",0) for r in all_roots)==125
roots_csv=Z/"root-coverage.csv"
columns=["split","root","partition_count","planned","joint_valid","start_active","outside_any_observed",
         "radial_admitted_after_input_and_start","nominal_after_reach_before_projection",
         "nominal_after_hand_projection","complete","five_frame_complete_from_frozen_candidates",
         "any_physics_substep","actual_substeps","old_complete",*reasons.values()]
with roots_csv.open("w",encoding="utf-8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=columns)
    w.writeheader()
    for r in all_roots:
        w.writerow({key:(r[key] if key in r else r["counts"].get(key,r["failure_and_complete"].get(key,0))) for key in columns})
def git(where):
    return subprocess.check_output(["git","-C",str(where),"rev-parse","HEAD"],text=True).strip()
hash_inputs=[D/"dexgym/scripts/s0_5_campaign_teleop"/n for n in
    ("build_causal_native_rmb.py","reprocess_sdk_hand_zero.py","screen_causal_rmb_physics.py","screen_rmb_submillimeter.py","sdk_hand_zero_projection.py")]
hash_inputs += [Z/n for n in ("run_native.py","build_native5.py","screen_margin5.py","run_replay.py","audit_recount.py")]
hash_inputs += [X/n for n in ("branch_probe.cpp","probe.py","libbranch_probe.so")]
out={"schema":"s05.original_start_arm_margin5_reach_screen_cohort.v1","scope":"DIAGNOSTIC_ONLY",
     "formal_coverage_credit":False,"training_authority":False,"original_hmb_totals":plan["original_hmb_totals"],
     "roots_complete":32,"arm_joint_limit_margin_deg":5,"hard_joint_limits_unchanged":True,
     "start": "Exact equality to original START arrays, latch generations, human intent and raw native TCP target arrays",
     "radial_bound":"A recorded native SDK TCP target is transformed to the orientation-aware arm wrist-center geometry and checked against the signed side-specific hard radial extent. Both observed sides must be in radius.",
     "physics":"Actual signed MuJoCo, 10 observed 500 Hz substeps for complete rows, 50 Hz reference.",
     "minimum_nominal_clearance_mm":0,"strict_dynamic_penetration_limit_mm":1,"realtime_or_hardware_qualification":False,
     "pinned_dexgym_revision":git(D/"dexgym"),"parent_cohort_sha256":plan["parent_sha256"],
     "implementation_sha256":{str(p):file_sha(p) for p in hash_inputs},
     "raw_substep_and_rejection_evidence":"Per-root reference and physical manifests below. Candidate indexes select only physically completed rows.",
     "totals":dict(tot),"reason_counts":dict(failure),"nominal_unavailable_native_groups":dict(nominal_groups),
     "nominal_unavailable_safety_pairs":dict(nominal_safety),"splits":phase,
     "artifacts":{"tick_ledger":{"name":per_tick.name,"sha256":file_sha(per_tick)},
                  "root_table":{"name":roots_csv.name,"sha256":file_sha(roots_csv)}},
     "audit_wall_seconds":perf_counter()-t}
write_json(Z/"cohort-manifest.json",out)
summary={k:out[k] for k in ("scope","original_hmb_totals","roots_complete","totals","reason_counts",
                              "nominal_unavailable_native_groups","nominal_unavailable_safety_pairs","artifacts")}
summary["by_split"]={k:{j:v[j] for j in ("counts","reasons")} for k,v in phase.items()}
summary["cohort_manifest_sha256"]=file_sha(Z/"cohort-manifest.json")
write_json(Z/"coverage-summary.json",summary)
print("TOTAL",dict(tot),flush=True)
print("REASONS",dict(failure),flush=True)

