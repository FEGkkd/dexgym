from collections import Counter
from pathlib import Path
from time import perf_counter
import hashlib,json,sys
import numpy as np
from screen_causal_rmb_physics import Reason, read_arrays
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha, write_json

run=Path(sys.argv[1]); started=perf_counter()
path=run/"full/cohort-manifest.json"
s=json.loads(path.read_bytes())
assert s["selected_roots"]==32 and s["replayed_roots"]==32
results={}
root_lead=[]
for split,v in s["splits"].items():
 counts=Counter()
 for root in v["roots"]:
  refs=[root[k] for k in ("reference","parent_physical","physical")]
  paths=[Path(r["path"]) for r in refs]
  assert all(file_sha(p)==a["sha256"] for p,a in zip(paths,refs,strict=True))
  src,old,new=[json.loads(p.read_bytes()) for p in paths]
  assert new["sampled_clearance_min_m"]==-.001 and new["nominal_clearance_min_m"]==0
  assert new["candidate_manifest_sha256"]==refs[0]["sha256"]==old["candidate_manifest_sha256"]
  assert new["parent_physical_sha256"]==refs[1]["sha256"]
  root_counts=Counter()
  after_old_contact=Counter()
  for k,e,f in zip(src["partitions"],old["partitions"],new["partitions"],strict=True):
   x=read_arrays(paths[0].parent,k,("tick_ns","q_nominal","five_frame_candidate"))
   b=read_arrays(paths[1].parent,e,("tick_ns","physical_valid","reason"))
   a=read_arrays(paths[2].parent,f,("tick_ns","q_issued","physical_valid","physical_substeps","reason",
         "history_valid","substep_observed","clearance_substep_m","penetration_substep_m"))
   np.testing.assert_array_equal(x["tick_ns"],b["tick_ns"])
   np.testing.assert_array_equal(x["tick_ns"],a["tick_ns"])
   complete=a["physical_valid"]
   np.testing.assert_array_equal(complete,a["reason"]==Reason.COMPLETE)
   assert (a["physical_substeps"][complete]==10).all() and a["substep_observed"][complete].all()
   assert (a["clearance_substep_m"][complete]>-.001).all()
   np.testing.assert_array_equal(a["q_issued"][complete],x["q_nominal"][complete])
   old_contact=b["reason"]==Reason.ACTUAL_CONTACT
   rc=Counter(Reason(int(i)).name for i in a["reason"][old_contact])
   after_old_contact.update(rc)
   root_counts.update({
    "planned":len(complete),"prior_complete":int(b["physical_valid"].sum()),
    "new_complete":int(complete.sum()),"prior_contact_stop":int(old_contact.sum()),
    "prior_contact_now_complete":int((complete&old_contact).sum()),
    "only_new_complete":int((complete&~b["physical_valid"]).sum()),
    "only_prior_complete":int((~complete&b["physical_valid"]).sum()),
    "after_actual_contact_stops":int((a["reason"]==Reason.ACTUAL_CONTACT).sum()),
    "after_actual_clearance_stops":int((a["reason"]==Reason.ACTUAL_CLEARANCE).sum()),
    "history_intersect_original_candidates":int((a["history_valid"]&x["five_frame_candidate"]).sum())})
  assert root_counts["planned"]==root["planned_ticks"]
  assert root_counts["new_complete"]==root["physical"]["counts"]["completed_rows"]
  assert root_counts["prior_contact_stop"]==sum(after_old_contact.values())
  assert root_counts["prior_contact_now_complete"]==after_old_contact.get("COMPLETE",0)
  counts.update(root_counts)
  root_lead.append(dict(root=root["root"],split=split,paired=dict(root_counts),
                        after_prior_contact=dict(after_old_contact)))
 results[split]=dict(counts)
total=Counter()
for value in results.values(): total.update(value)
assert total["planned"]==116613 and total["prior_contact_stop"]==14960
assert total["prior_contact_now_complete"]<=total["prior_contact_stop"]
print("AUDIT",json.dumps(dict(total)),flush=True)
write_json(run/"verified-1mm-summary.json",{
 "scope":"DIAGNOSTIC_ONLY","parent_result_sha256":file_sha(path),"root_count":32,
 "nominal_minimum_clearance_mm":0,"strict_actual_penetration_limit_mm":1,
 "method":"Independent original-tick join of validated physical state/reason ledgers.",
 "split_counts":results,"totals":dict(total),"roots":root_lead,
 "audit_sha256":file_sha(Path(__file__)),"wall_seconds":perf_counter()-started})
