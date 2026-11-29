from pathlib import Path
from collections import Counter
import csv,gzip,sys
import numpy as np
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha,write_json
from reprocess_sdk_hand_zero import load_json

O=Path(sys.argv[1])
data=load_json(O/"failure-census.json")
f=O/"left-hold-tick-ledger.csv.gz"
roots=[]
codes=Counter()
native=Counter()
axes=Counter()
counts=Counter()
with gzip.open(f,"wt",encoding="utf-8",newline="") as fp:
    w=csv.writer(fp)
    w.writerow(["root","split","tick_ns","root_tick_index","native_code","native_safety_detail","observed_candidate_bound",
                "reported_joint_axes","exact_original_pose_under_hard_limits","exact_original_pose_with_5deg",
                "min_seed_displacement_deg","static_FK_position_error_mm","static_FK_rotation_error_deg"])
    for root in sorted(data["roots"],key=lambda r:(r["split"],-r["count"],r["root"])):
        reasons=root["reasons"]
        row=[root[k] for k in ("root","split","count")]
        row.extend(reasons.get(k,0) for k in ("IK_FAILURE","JOINT_LIMIT","OK_CODE_BUT_HOLD"))
        codes.update(reasons)
        if not root["count"]:
            roots.append(row+[0,0,0,""])
            continue
        folder=O/root["root"].removeprefix("capture:")
        st=np.load(folder/"static.npz",allow_pickle=False)
        details=load_json(folder/"left-rejections.json")
        trace_path=folder/"left-rejections.jsonl"
        assert file_sha(trace_path)==details["sha256"]
        import json
        log={x["row"]:x for x in (json.loads(l) for l in trace_path.read_text().splitlines())}
        assert len(log)==len(st["row"])==root["count"]
        h=st["exact_hard"]
        s=st["exact_5"]
        assert np.all(h[s])
        stats={"exact_hard":int(h.sum()),"exact_5":int(s.sum()),"hard_only":int((h&~s).sum()),
               "no_hard_witness":int((~h).sum())}
        counts.update(stats)
        native.update(details["reasons"])
        axes.update(details["reported_bound_axes_nonexclusive"])
        ax=" ".join(f"{k}={v}" for k,v in sorted(details["reported_bound_axes_nonexclusive"].items()))
        roots.append(row+[stats[k] for k in ("exact_5","hard_only","no_hard_witness")]+[ax])
        for j,i in enumerate(st["row"]):
            l=log[int(i)]
            assert l["tick_ns"]==st["tick_ns"][j] and l["original_code"]==st["code"][j]
            err=st["fk_error"][j]
            name=l["classified_bound"]
            w.writerow([root["root"],root["split"],int(st["tick_ns"][j]),int(i),int(st["code"][j]),l["safety_reason"],
                        name or "",",".join("J"+str(k) for k in l["violation_axes"].get(name,[])),bool(h[j]),bool(s[j]),
                        float(st["min_seed_delta_deg"][j]) if h[j] else "",
                        float(err[0]) if h[j] else "",float(err[1]) if h[j] else ""])
r=O/"left-hold-by-root.csv"
with r.open("w",encoding="utf-8",newline="") as fp:
    w=csv.writer(fp)
    w.writerow(["root","split","only_left_HOLD","IK_FAILURE","JOINT_LIMIT","OK_CODE_BUT_HOLD","static_exact_5deg",
                "static_exact_hard_only","no_hard_witness_in_scan","observed_returned_limit_axes_nonexclusive"])
    w.writerows(roots)
assert sum(codes.values())==sum(native.values())==11163
assert sum(counts[k] for k in ("exact_5","hard_only","no_hard_witness"))==11163
assert len(roots)==32
clips=[]
for item in load_json(O/"clip-plan.json")["clips"]:
    q=load_json(O/(item["name"]+".json"))
    bank=O/(item["name"]+".npz")
    assert file_sha(bank)==q["arrays_sha256"]
    v=np.load(bank,allow_pickle=False)
    for lane in ("held","alt"):
        assert (v[lane+"_substeps"][v[lane+"_complete"]]==10).all()
        np.testing.assert_array_equal(v[lane+"_substeps"],v[lane+"_substep_mask"].sum(1))
    n=q["tracking_recovered_vs_hold"]
    assert n==int(v["recovered"].sum())
    assert n==int((v["alt_matched_alternate"] & ~v["held_track"]).sum())
    both=(v["held_reason"]>=0)&(v["alt_reason"]>=0)
    np.testing.assert_array_equal(v["held_issued"][both,7:],v["alt_issued"][both,7:])
    for lane in ("held","alt"):
        last=np.flatnonzero(v[lane+"_reason"]==6)
        if len(last)==1 and last[0]>0:
            j=last[0]
            delta=np.abs(v[lane+"_issued"][j]-v[lane+"_issued"][j-1])
            names=[int(k) for k in np.flatnonzero(delta>np.r_[np.full(14,.027),np.full(40,.10)]+1e-9)]
            q["command_step_block_axis_indices_"+lane]=names
    clips.append(q)
out={"scope":"DIAGNOSTIC_ONLY","parent_cohort_manifest_sha256":data["parent_sha256"],"left_only_hold":11163,
    "roots_with_hold":sum(row[2]>0 for row in roots),"native_code_counts":dict(codes),"native_detail_counts":dict(native),
    "native_reported_limit_axes_nonexclusive":dict(axes),"exact_static_scan":dict(counts),
    "original_START_fixed":True,"original_TCP_target_fixed":True,"arm_reserve_deg":5,"hard_joint_limits_fixed":True,
    "tracking_gate_mm_deg":[10,5],"planned_clip_ticks":sum(q["ticks"] for q in clips),
    "tracking_recovered_vs_physical_hold":sum(q["tracking_recovered_vs_hold"] for q in clips),
    "recovered_when_both_execute":sum(q["tracking_recovered_with_both_physically_complete"] for q in clips),
    "static_numeric_orientation":load_json(O/"orientation-diagnostic.json"),"clips":clips,
    "artifacts":{p.name:file_sha(p) for p in (r,f,O/"failure-census.json",O/"clip-plan.json")}}
write_json(O/"left-hold-summary.json",out)
print("codes",codes,"native",native,"axes",axes,"static",counts,"gains",out["tracking_recovered_vs_physical_hold"],flush=True)
