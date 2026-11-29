"""Apply the original-START 5 degree wrist reach filter before sampled MuJoCo."""
from collections import Counter
import csv
from enum import IntEnum
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from build_causal_native_rmb import ACTIVE
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha,write_json
from dexgym.tasks.direct.wholebody_s05.v1.task.physics import signature
from reprocess_sdk_hand_zero import (
    LANES,PARTITION_METADATA,RECEIPT_FIELDS,RootProjection,indexed,load_json,
    physical_manifest,statistics,verified_manifest,write_tables,
)
from screen_causal_rmb_physics import FIELDS,MAX_STEP_RAD,Reason,read_arrays
from screen_rmb_submillimeter import DYNAMIC_LIMIT_M,SubmillimeterScreen
from swept_live_guard import SIGNED_SHA,verified_robot


class ReachStop(IntEnum):
    WRIST_OUTSIDE_ARM_REACH = 16
    WRIST_REACH_UNOBSERVED = 17


class ArmedReachScreen(SubmillimeterScreen):
    def run_row(self, source, i, values):
        observed = super().run_row(source, i, values)
        if observed in (Reason.INPUT_INVALID,Reason.START_UNAVAILABLE):
            return observed
        if source["wrist_reach_allowed"][i]:
            return observed
        if observed != Reason.NOMINAL_UNAVAILABLE or values["physical_substeps"][i] != 0:
            raise ValueError("Unadmitted wrist target entered the Servo")
        if source["wrist_out_of_reach"][i].any():
            return ReachStop.WRIST_OUTSIDE_ARM_REACH
        return ReachStop.WRIST_REACH_UNOBSERVED


def evaluate_reach(probe, target, advertised_mask):
    shape=advertised_mask.shape
    if shape!=(len(target),2):
        raise ValueError("Native wrist target mask shape mismatch")
    radius=np.zeros(shape,dtype="<f8")
    radial=np.zeros(shape,dtype="<f8")
    known=np.zeros(shape,dtype=bool)
    for i,s in zip(*np.nonzero(advertised_mask),strict=True):
        pose=target[i,s]
        if not np.isfinite(pose).all():
            continue
        data=probe.workspace(int(s),pose)
        if data is None:
            continue
        values=data["target_radial_mm"],data["radius_mm"]
        if not np.isfinite(values).all() or values[0]<0 or values[1]<=0:
            continue
        radial[i,s],radius[i,s]=values
        known[i,s]=True
    outside=known & (radial>radius)
    return {"wrist_reach_known":known,"wrist_radial_mm":radial,"wrist_radial_bound_mm":radius,
            "wrist_out_of_reach":outside,"wrist_reach_allowed":known.all(1)&~outside.any(1)}


def same_partition(original,new):
    for key in PARTITION_METADATA:
        if new[key]!=original[key]:
            raise ValueError(f"Partition origin changed: {key}")
    fixed={"tick_ns","cutoff_ns","generation","segment","joint_valid","five_frame_candidate",
           "start_active","human_world_from_recording","native_marvin_tcp_target",
           "native_marvin_tcp_target_mask","safety_permission"}
    fixed.update(key for key in original["arrays"] if key.startswith(("human_","hmb_","native_wuji_")))
    for key in sorted(fixed):
        if original["arrays"][key]!=new["arrays"][key]:
            raise ValueError(f"Mapping, causal input or target changed at {key} / {new['key']}")


def read_root(base,root_dir,probe_dir):
    from probe import Probe
    job=load_json(base/"job.json")
    native_step=load_json(base/"native-step.json")
    overrides=load_json(base/"effective-native-profile.json")
    p=Probe(probe_dir)
    if (native_step["exit"]!=0 or overrides["joint_limit_margin_deg"]!=5
            or overrides["hard_lower_rad"]!=p.hard[0].tolist() or overrides["hard_upper_rad"]!=p.hard[1].tolist()
            or overrides["solution_lower_rad"]!=list(p.profile.solution_lower)
            or overrides["solution_upper_rad"]!=list(p.profile.solution_upper)):
        raise ValueError("Native worker did not preserve the hard and solution range identities")
    _old_path,old=verified_manifest(job["old_native"])
    prior_path,prior=verified_manifest(job["old_physical"])
    source_path=base/"native/manifest.json"
    source=load_json(source_path)
    for key in ("root","split","planned_ticks","denominators","start","timing","calibration",
                "signed_model_sha256","source_manifest_sha256","source_identities","joint_names"):
        if source[key]!=old[key]:
            raise ValueError(f"Native reference changed fixed input {key}")
    for key in ("wuji_events","wuji_event_stages","wuji_side_generation_resets","loaded_wuji","teleop_revision"):
        if source["native"][key]!=old["native"][key]:
            raise ValueError(f"Native replay changed fixed SDK evidence {key}")
    for key in ("frames_sha256","marvin_config_sha256","marvin_bridge_sha256","native_wuji_events_sha256"):
        if source["identity"][key]!=old["identity"][key]:
            raise ValueError(f"Native replay changed fixed identity {key}")
    model=root_dir/"dexgym/source/dexgym/assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml"
    receipt=root_dir/"dexgym/docs/s0-5/campaign/evidence/dcr009-stage-two/model_frame_receipt.json"
    robot=verified_robot(model,SIGNED_SHA,load_json(receipt)["model_identity"]["signed"])
    screen=ArmedReachScreen(robot,sampled_clearance_m=0.)
    if (prior["signed_model_sha256"]!=SIGNED_SHA or source["joint_names"]!=list(robot.names)
            or prior["servo_signature"]["sha256"]!=signature(robot,screen.profile)["sha256"]
            or prior["command_max_step_rad"]!=MAX_STEP_RAD.tolist()
            or prior["sampled_clearance_min_m"]!=-DYNAMIC_LIMIT_M):
        raise ValueError("Prior and current runs are not Servo/model-matched")
    return job,p,old,prior_path,prior,source_path,source,robot,screen

def process(base,root_dir,probe_dir):
    torch.set_num_threads(1)
    t0=perf_counter()
    job,probe,old,prior_path,prior,source_path,source,robot,screen=read_root(base,root_dir,probe_dir)
    ref_dir=base/"reference"
    phy_dir=base/"physical"
    ref_dir.mkdir()
    phy_dir.mkdir()
    projector=RootProjection(robot)
    refs,steps,indices,prior_idx=[],[],[],[]
    counts=Counter()
    unavailable_groups,unavailable_safety=Counter(),Counter()
    route_active=np.array(ACTIVE,dtype=int)
    lane_names=source["native"]["status_group_order"]
    code_names={code:name for name,code in source["native"]["status_codes"].items()}
    previous_projected=job["old_projected"]["sha256"]
    interval_case="capture:84d75398497941b2ac85b0f3"
    log_path=ref_dir/"projection.csv.gz"
    fields=(*FIELDS,"q_nominal_mask","root_tick_index","five_frame_candidate","native_marvin_tcp_target",
            "native_marvin_tcp_target_mask","native_status","native_marvin_safety_code","nominal_arm_available_ns")
    with gzip.open(log_path,"wt",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=RECEIPT_FIELDS)
        writer.writeheader()
        for orig,entry,earlier in zip(old["partitions"],source["partitions"],prior["partitions"],strict=True):
            same_partition(orig,entry)
            if any(entry[k]!=earlier[k] for k in PARTITION_METADATA):
                raise ValueError("Prior physics and current reference partition identity differs")
            raw=read_arrays(source_path.parent,entry,fields)
            before=read_arrays(prior_path.parent,earlier,("tick_ns","physical_valid","reason"))
            np.testing.assert_array_equal(raw["tick_ns"],before["tick_ns"])
            original_q=read_arrays(Path(job["old_native"]["path"]).parent,orig,("q_nominal",))["q_nominal"]
            np.testing.assert_array_equal(raw["q_nominal"][:,14:],original_q[:,14:])
            aq=raw["native_marvin_tcp_target_mask"].any(1)
            if np.any(raw["nominal_arm_available_ns"][aq]>raw["tick_ns"][aq]):
                raise ValueError("Future arm command used for wrist reach checking")
            reach=evaluate_reach(probe,raw["native_marvin_tcp_target"],raw["native_marvin_tcp_target_mask"])
            outside=reach["wrist_out_of_reach"]
            allowed=reach["wrist_reach_allowed"]
            jointly=raw["joint_valid"] & raw["start_active"]
            exists=raw["nominal_valid"]
            ready=jointly & allowed
            initial=exists & ready
            data=raw | reach | {"nominal_valid":initial,"native_before_reach_nominal_valid":exists}
            corrected=projector.partition(data,writer)
            rows=screen.partition(corrected)
            done=rows["physical_valid"]
            history=rows["history_valid"] & raw["five_frame_candidate"]
            observed=rows["physical_substeps"]
            side=outside.any(1)
            codes=rows["reason"]
            np.testing.assert_array_equal(done,codes==Reason.COMPLETE)
            if (np.any(done&~corrected["nominal_valid"]) or np.any(observed[~ready])
                    or np.any(rows["q_issued"][done]!=corrected["q_nominal"][done])
                    or not rows["substep_observed"][done].all()
                    or np.any(observed[done]!=10)
                    or np.any(rows["clearance_substep_m"][done]<=-DYNAMIC_LIMIT_M)):
                raise ValueError("Physical execution proof violated a retained/rejected boundary")
            if job["root"]==interval_case:
                validation28=(raw["tick_ns"]//1_000_000>=48_600)&(raw["tick_ns"]//1_000_000<=51_080)
                if np.any(~outside[validation28]) or np.any(done[validation28]):
                    raise ValueError("Validation 28 supervised wrist-reach control changed")
                counts["validation28_pinned_control_rows"]+=int(validation28.sum())
            nominal_loss=codes==Reason.NOMINAL_UNAVAILABLE
            for row in raw["native_status"][nominal_loss]:
                label="+".join(f"{lane_names[j]}:{code_names[int(n)]}" for j,n in enumerate(row) if n not in route_active)
                unavailable_groups[label or "ALL_NATIVE_GROUPS_ACTIVE_BUT_FULL_NOMINAL_UNAVAILABLE"]+=1
            for left,right in raw["native_marvin_safety_code"][nominal_loss]:
                unavailable_safety[f"L{int(left)}_R{int(right)}"]+=1
            counts.update({
                "planned":len(done),"joint_valid":int(raw["joint_valid"].sum()),
                "five_frame_candidate":int(raw["five_frame_candidate"].sum()),"start_active":int(raw["start_active"].sum()),
                "radial_admitted_after_input_and_start":int(ready.sum()),
                "outside_any_observed":int(side.sum()),"outside_left_observed":int(outside[:,0].sum()),
                "outside_right_observed":int(outside[:,1].sum()),"outside_both_observed":int(outside.all(1).sum()),
                "native_nominal_before_filter":int((jointly&exists).sum()),
                "nominal_after_reach_before_projection":int(initial.sum()),
                "nominal_after_hand_projection":int(corrected["nominal_valid"].sum()),
                "complete":int(done.sum()),"five_frame_complete_from_frozen_candidates":int(history.sum()),
                "resets":int(rows["reset_boundary"].sum()),"actual_substeps":int(observed.sum()),
                "any_physics_substep":int((observed>0).sum()),
                "old_complete":int(before["physical_valid"].sum()),
                "old_complete_among_reach_filtered":int((before["physical_valid"]&~ready).sum()),
                "old_complete_among_same_radial_admitted":int((before["physical_valid"]&ready).sum()),
                "new_only_complete":int((done&~before["physical_valid"]).sum()),
                "old_only_complete":int((before["physical_valid"]&~done).sum()),
            })
            refs.append(write_tables(ref_dir,entry,corrected))
            steps.append(write_tables(phy_dir,entry,rows))
            indices.append(raw["root_tick_index"][done])
            prior_idx.append(raw["root_tick_index"][history])
    if counts["planned"]!=job["planned_ticks"] or sum(screen.reason_counts.values())!=job["planned_ticks"]:
        raise ValueError("Root execution or failure denominator differs from signed data")
    if job["root"]==interval_case and counts["validation28_pinned_control_rows"]!=125:
        raise ValueError("Validation 28 known control coverage differs")
    reference={
        "schema":"s05.start_original_margin5_rmb_candidate.v1","scope":"DIAGNOSTIC_ONLY",
        "formal_coverage_credit":False,"training_authority":False,
        **{k:source[k] for k in ("root","split","planned_ticks","denominators","joint_names","signed_model_sha256")},
        "parent_reference":{"path":str(source_path),"sha256":file_sha(source_path)},
        "reach_rule":"Both signed native TCP goals must have observed orientation-aware wrist centers at or within the corresponding hard radial extent.",
        "arm_soft_margin_deg":5,"start_mapping":"Exact same frozen per-generation START; baseline shift is zero.",
        "candidate_clearance_mm":0,"partition_count":len(refs),"partitions":refs,"projection_status_ids":LANES,
        "projection_log":{"path": "projection.csv.gz","sha256":file_sha(log_path)},
        "projection_counts":dict(projector.counts),"projection_statuses":dict(projector.statuses),
        "arm_limit_receipt_sha256":file_sha(base/"effective-native-profile.json"),
        "native_reference_before_filter_retained":True,
    }
    ref_path=ref_dir/"manifest.json"
    write_json(ref_path,reference)
    physics=physical_manifest(reference,ref_path,robot,screen,steps,t0)
    physics.update(schema="s05.start_original_margin5_sampled_mujoco.v1",
                   scope="DIAGNOSTIC_ONLY_SUBMILLIMETER_SAMPLED_MUJOCO",sampled_clearance_min_m=-DYNAMIC_LIMIT_M,
                   strict_sampled_clearance_comparison="greater_than",
                   parent_physical_sha256=file_sha(prior_path),reason_ids=physics["reason_ids"]|{r.name:r.value for r in ReachStop})
    phy_path=phy_dir/"manifest.json"
    write_json(phy_path,physics)
    np.savez_compressed(base/"candidate-index.npz",root_tick_index=np.concatenate(indices),
                        five_frame_root_tick_index=np.concatenate(prior_idx))
    result={"root":job["root"],"split":job["split"],"status":"DIAGNOSTIC_REPLAYED","counts":dict(counts),
            "failure_and_complete":dict(screen.reason_counts),"nominal_unavailable_native_groups":dict(unavailable_groups),
            "nominal_unavailable_safety_pairs":dict(unavailable_safety),
            "partition_count":len(refs),"manifests":{"reference":indexed(ref_path,reference,reference["projection_counts"]),
                "physical":indexed(phy_path,physics,physics["physical_counts"],physics["reason_counts"]),
                "native":indexed(source_path,source,source["row_counts"]),
                "candidate_index":{"path":str(base/"candidate-index.npz"),"sha256":file_sha(base/"candidate-index.npz")}},
            "source_code_sha256":file_sha(Path(__file__)),"old_projected_sha256":previous_projected,
            "wall_seconds":perf_counter()-t0}
    write_json(base/"replay-receipt.json",result)
    print(job["split"],job["root"],dict(counts),dict(screen.reason_counts),flush=True)

if __name__=="__main__":
    process(*map(Path,sys.argv[1:4]))
