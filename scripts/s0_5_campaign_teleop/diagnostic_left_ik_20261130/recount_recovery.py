from collections import Counter
import csv
from pathlib import Path
import sys
import numpy as np
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha,write_json
from screen_rmb_left_ik_recovery import load,read_table,PHYSICS_FIELDS,REFERENCE_FIELDS,NATIVE_FIELDS,all_roots,trigger_mask
from screen_causal_rmb_physics import Reason
from screen_margin5 import ReachStop

N,Z=map(Path,sys.argv[1:])
parent=load(Z/"cohort-manifest.json")
manifest=load(N/"candidate-overlay-manifest.json")
summary=manifest["summary"]
replay=manifest["replayed"]
assert manifest["base_cohort"]["sha256"]==file_sha(Z/"cohort-manifest.json")
assert summary["recovery_source_sha256"]==file_sha(N/"screen_rmb_left_ik_recovery.py")
counts=Counter()
seed_no_chain=Counter()
seed_chain=Counter()
root_rows=[]
codes={i.value:i.name for group in (Reason,ReachStop) for i in group}
for r in all_roots(parent):
    key=r["root"]
    if key not in replay:
        counts["planned"]+=r["counts"]["planned"]
        for name in ("old","physical","qualified"):
            counts[name]+=r["counts"]["complete"]
        root_rows.append([r["split"],key,0,0,r["counts"]["complete"],r["counts"]["complete"],
                          r["counts"]["complete"],0,0,0])
        continue
    rc=replay[key]
    p=Path(rc["overlay"]["path"])
    assert file_sha(p)==rc["overlay"]["sha256"]
    ev=Path(rc["eligible_ledger"]["path"])
    assert file_sha(ev)==rc["eligible_ledger"]["sha256"]
    ledger={row["row"]:row for row in load(ev)}
    a,m=read_table(r["manifests"]["native"],NATIVE_FIELDS)
    ref,_=read_table(r["manifests"]["reference"],REFERENCE_FIELDS)
    old,_=read_table(r["manifests"]["physical"],PHYSICS_FIELDS)
    rows=a["root_tick_index"]
    z=np.load(p,allow_pickle=False)
    outids=z["root_tick_index"]
    outpos=np.searchsorted(rows,outids)
    np.testing.assert_array_equal(rows[outpos],outids)
    np.testing.assert_array_equal(z["tick_ns"],old["tick_ns"][outpos])
    allowed=trigger_mask(a,old,m)
    eligible=z["eligible"]
    cont=(z["reason"]==Reason.COMPLETE)
    selected=z["candidate_valid"]
    assert allowed[outpos[eligible]].all() and ref["wrist_reach_allowed"][outpos[eligible]].all()
    assert not np.any(selected & ~cont)
    np.testing.assert_array_equal(z["physical_substeps"],z["substep_observed"].sum(1))
    assert (z["physical_substeps"][cont]==10).all() and not z["reset_boundary"][eligible].any()
    after=old["physical_valid"].copy()
    after[outpos]=selected
    np.testing.assert_array_equal(rows[after],z["accepted_root_tick_index"])
    for i,j in enumerate(outids):
        j=int(j)
        if j not in ledger:
            continue
        v=ledger[j]
        good=(v["physical_complete"] and v["left_error_mm_deg"][0]<=10.
                and v["left_error_mm_deg"][1]<=5.)
        assert v["physical_complete"]==bool(cont[i]) and good==bool(selected[i])
    k=0
    for s,e in rc["simulation_blocks"]:
        indices=outids[k:k+e-s]
        mode=[ledger[int(j)]["mode"] if int(j) in ledger else "ORIGINAL" for j in indices]
        first=next((j for j,v in enumerate(mode) if v in ("EXACT_IK","RATE_LIMITED_REJOIN")),len(mode))
        np.testing.assert_array_equal(z["reason"][k:k+first],old["reason"][s:s+first])
        previous=None
        for i,j in enumerate(indices):
            entry=ledger.get(int(j))
            current=codes[int(z["reason"][k+i])]
            if entry and entry["outcome"]=="NO_CONTIGUOUS_SAFE_SEED":
                if previous is None:
                    label="CLOCK_GENERATION_OR_SOURCE_SEGMENT_BOUNDARY"
                else:
                    label=previous
                seed_chain[label]+=1
                if i==0 or (int(indices[i-1]) not in ledger or
                            ledger[int(indices[i-1])]["outcome"]!="NO_CONTIGUOUS_SAFE_SEED"):
                    seed_no_chain[label]+=1
                previous=label
            else:
                if current=="NOMINAL_UNAVAILABLE" and not entry:
                    q=m["native"]["status_codes"]
                    j0=s+i
                    is_left=(a["native_status"][j0,0]==q["NATIVE_ARM_HOLD"])
                    previous="PREVIOUS_LEFT_HOLD_OUTSIDE_ELIGIBLE_SET" if is_left else "PREVIOUS_OTHER_NOMINAL_UNAVAILABLE"
                else:
                    previous=entry["outcome"] if entry and current!="COMPLETE" else current
        k+=e-s
    old_good=old["physical_valid"][outpos]
    new_good=selected
    count_old=int(old["physical_valid"].sum())
    count_phy=count_old+int(cont.sum())-int(old_good.sum())
    count_quality=int(after.sum())
    totals=(len(ledger),int((eligible&cont).sum()),count_old,count_phy,count_quality,int((eligible&new_good).sum()))
    assert totals[2:]==tuple(rc["counts"][q] for q in ("original_complete","new_physical_complete","new_candidate_usable","new_candidate_usable_on_eligible"))
    gained=int((~old_good&~eligible&new_good).sum())
    lost=int((old_good&~eligible&~new_good).sum())
    root_rows.append([r["split"],key,*totals,gained,lost,k])
    counts.update(planned=len(rows),old=count_old,physical=count_phy,qualified=count_quality,eligible=totals[0],
                  physically_replayed_eligible=totals[1],tracked_eligible=totals[-1],
                  gained_native_context=gained,lost_native_context=lost)
assert len(root_rows)==32
assert counts["planned"]==116613 and counts["eligible"]==2241
assert sum(seed_chain.values())==summary["eligible_outcomes"]["NO_CONTIGUOUS_SAFE_SEED"]
assert counts["qualified"]-counts["old"]==counts["tracked_eligible"]+counts["gained_native_context"]-counts["lost_native_context"]
f=N/"root-recovery-coverage.csv"
with f.open("w",encoding="utf-8",newline="") as fp:
    w=csv.writer(fp)
    w.writerow(["split","root","eligible","eligible_10_substeps","baseline_complete","new_physical_complete",
                "new_candidate_usable","eligible_tracking_recovered","gained_noneligible","lost_noneligible","replayed_ticks"])
    w.writerows(root_rows)
out={"cohort_sha256":file_sha(N/"candidate-overlay-manifest.json"),
     "ledger_sha256":file_sha(N/"eligible-outcomes.csv"),"root_table_sha256":file_sha(f),"totals":dict(counts),
     "no_seed_chain_origin_by_tick":dict(seed_chain),"no_seed_chain_origin_by_span":dict(seed_no_chain)}
write_json(N/"independent-recount.json",out)
print(out,flush=True)
