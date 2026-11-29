from pathlib import Path
from collections import Counter
import sys
import numpy as np
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha,write_json
from reprocess_sdk_hand_zero import load_json,verified_manifest
from screen_causal_rmb_physics import Reason,read_arrays
from swept_live_guard import SIGNED_SHA,verified_robot

Z,D=map(Path,sys.argv[1:3])
parent=load_json(Z/"cohort-manifest.json")
model=D/"dexgym/source/dexgym/assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml"
receipt=D/"dexgym/docs/s0-5/campaign/evidence/dcr009-stage-two/model_frame_receipt.json"
robot=verified_robot(model,SIGNED_SHA,load_json(receipt)["model_identity"]["signed"])
classes=Counter()
crossed=Counter()
root_counts={}
for split in parent["splits"].values():
    for root in split["roots"]:
        if root["failure_and_complete"].get("ACTUAL_LIMIT",0)==0:
            continue
        src,physics=verified_manifest(root["manifests"]["physical"])
        for entry in physics["partitions"]:
            a=read_arrays(src.parent,entry,("reason","physical_substeps"))
            relevant=a["reason"]==Reason.ACTUAL_LIMIT
            if not relevant.any():
                continue
            b=read_arrays(src.parent,entry,("joint_margin_substep_rad","coupling_margin_substep_rad","q_substep",
                                            "substep_observed"))
            n=len(a["reason"])
            category=Counter()
            for i in np.flatnonzero(relevant):
                ids=b["substep_observed"][i]
                p=b["q_substep"][i,ids]
                low,high=robot.bounds.T
                j=b["joint_margin_substep_rad"][i,ids]<-2e-6
                k=b["coupling_margin_substep_rad"][i,ids]<-2e-6
                if j.any():
                    diff=np.minimum(p-low,high-p)
                    for axis in np.flatnonzero((diff<-2e-6).any(0)):
                        crossed[robot.names[int(axis)]]+=1
                kind=("HARD_AXIS_AND_COUPLING" if j.any() and k.any() else "HARD_AXIS" if j.any()
                      else "COUPLING" if k.any() else "NO_MARGIN_WITNESS")
                category[kind]+=1
            assert sum(category.values())==int(relevant.sum())
            slots=root_counts.setdefault(root["root"],Counter())
            slots.update(category)
            classes.update(category)
assert sum(classes.values())==parent["reason_counts"].get("ACTUAL_LIMIT",0)
a={"scope":"DIAGNOSTIC_ONLY","cohort_sha256":file_sha(Z/"cohort-manifest.json"),
   "actual_limit_substep_classes":dict(classes),"hard_axes_by_row_nonexclusive":dict(crossed),
   "root_counts":root_counts}
write_json(Z/"physical-limit-breakdown.json",a)
print("LIMIT RECOUNT",dict(classes),dict(crossed),flush=True)

