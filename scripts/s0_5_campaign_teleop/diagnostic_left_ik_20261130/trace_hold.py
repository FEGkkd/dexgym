"""Record the left native rejection at the identical 50 Hz sampling call site."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json,sys
import numpy as np
import build_causal_native_rmb as native
from dexgym.tasks.direct.wholebody_s05.v1.rmb import teleop_native
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha,write_json
from hold_common import roots,rows_of,left_only

Z,O=map(Path,sys.argv[1:3])
name=sys.argv[3]
root=next(x for x in roots(Z) if x["root"]==name)
a,meta=rows_of(root)
mask=left_only(a,meta)
tick_idx={int(a["tick_ns"][i]):i for i in np.flatnonzero(mask)}
p=O/name.removeprefix("capture:")
p.mkdir(exist_ok=True)
parent=Path(root["manifests"]["native"]["path"]).parent.parent
args=json.loads((parent/"job.json").read_text())["reference_arguments"]
args[args.index("--out")+1]=str(p/"trace_native")
load_profile=teleop_native.load_profile
profile=None
def with_margin(repo):
    global profile
    profile=load_profile(repo)
    assert profile.joint_limit_margin_deg==8
    profile.joint_limit_margin_deg=5
    return profile
teleop_native.load_profile=with_margin
fill=native.fill_nominal
ledger=p/"left-rejections.jsonl"
seen=set()
count=Counter()
axis=Counter()
limits=Counter()
with ledger.open("x") as f:
    def record(fields,i,timeline,tick,q,mask,codes,samples):
        fill(fields,i,timeline,tick,q,mask,codes,samples)
        if int(tick) not in tick_idx:
            return
        j=tick_idx[int(tick)]
        assert int(tick) not in seen
        seen.add(int(tick))
        np.testing.assert_array_equal(q,a["q_nominal"][j])
        np.testing.assert_array_equal(codes,a["native_status"][j])
        raw=timeline.arm_result
        arm=raw.native_arms[0]
        assert arm.safety_code==a["native_marvin_safety_code"][j,0]
        np.testing.assert_array_equal(fields["native_marvin_tcp_target"][i,0],a["native_marvin_tcp_target"][j,0])
        hard_low=np.array(profile.lower)
        hard_hi=np.array(profile.upper)
        margin=np.deg2rad(profile.joint_limit_margin_deg)
        box={"HARD":(hard_low,hard_hi),"SOLUTION":(np.array(profile.solution_lower),np.array(profile.solution_upper)),
             "UNIFORM_5":(hard_low+margin,hard_hi-margin)}
        cand=arm.joint_candidate
        violations={}
        for k,(low,hi) in box.items():
            bad=np.flatnonzero((cand<low-1e-8)|(cand>hi+1e-8))
            violations[k]=[int(j)+1 for j in bad] if np.isfinite(cand).all() else []
        count[arm.safety_reason or "EMPTY"]+=1
        category=next((x for word,x in (("hardware joint bounds","HARD"),("configured solution bounds","SOLUTION"),
                         ("uniform joint limit margin","UNIFORM_5")) if word in arm.safety_reason),None)
        if category is not None:
            limits[category]+=1
            if not violations[category]: axis["UNREPORTED_FINAL_AXIS"]+=1
            for j_axis in violations[category]:
                axis[f"J{j_axis}"]+=1
        f.write(json.dumps({"row":int(j),"tick_ns":int(tick),"original_code":int(arm.safety_code),
            "safety_reason":arm.safety_reason,"joint_candidate_deg":np.rad2deg(cand).tolist(),
            "held_q_deg":np.rad2deg(q[:7]).tolist(),"violation_axes":violations,
            "classified_bound":category,"raw_goal":raw.native_tcp_target[0].tolist(),
            "workspace_corrected":bool(arm.workspace_projected),"rate_limited":bool(arm.rate_limited),
            "attempt_target":arm.attempt_target.tolist(),"step_target":arm.step_target.tolist()},allow_nan=False)+"\n")
    native.fill_nominal=record
    native.main(args)
if len(seen)!=len(tick_idx):
    raise ValueError("Missing native left-only rejection samples")
write_json(p/"left-rejections.json",{"root":name,"count":len(seen),"reasons":dict(count),
    "classified_bound_counts":dict(limits),"reported_bound_axes_nonexclusive":dict(axis),"sha256":file_sha(ledger)})
print(name,len(seen),dict(count),dict(axis),flush=True)

