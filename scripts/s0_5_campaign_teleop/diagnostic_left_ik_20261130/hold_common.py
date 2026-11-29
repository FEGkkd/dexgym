from collections import Counter
from pathlib import Path
import sys
import numpy as np
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha,write_json
from reprocess_sdk_hand_zero import load_json,verified_manifest
from screen_causal_rmb_physics import Reason,read_arrays

def rows_of(root,names=None):
    paths={}
    for alias in ("native","reference","physical"):
        paths[alias]=verified_manifest(root["manifests"][alias])
    defaults={"native":("tick_ns","root_tick_index","q_nominal","q_nominal_mask","generation","segment",
        "native_status","native_marvin_safety_code","native_marvin_tcp_target","native_marvin_tcp_target_mask"),
        "reference":("wrist_reach_allowed",), "physical":("physical_valid","history_valid","reason")}
    bank={}
    for kind,fields in (defaults if names is None else names).items():
        p,m=paths[kind]
        groups=[read_arrays(p.parent,v,fields) for v in m["partitions"]]
        for k in fields:
            vals=np.concatenate([v[k] for v in groups])
            if k in bank:
                np.testing.assert_array_equal(bank[k],vals)
            else:
                bank[k]=vals
    return bank,paths["native"][1]

def left_only(a,meta):
    book=meta["native"]["status_codes"]
    active=(book["ACTIVE"],book["LIMITED_ACTIVE"])
    left=a["native_status"][:,0]==book["NATIVE_ARM_HOLD"]
    other=np.isin(a["native_status"][:,1:],active).all(1)
    return left & other & (a["reason"]==Reason.NOMINAL_UNAVAILABLE)

def roots(parent):
    m=load_json(parent/"cohort-manifest.json")
    return [r for s in ("Train","Validation") for r in m["splits"][s]["roots"]]

if __name__=="__main__":
    Z,O=map(Path,sys.argv[1:])
    O.mkdir(exist_ok=True)
    out=[]
    codes={11:"IK_FAILURE",17:"JOINT_LIMIT",0:"OK_CODE_BUT_HOLD"}
    for r in roots(Z):
        a,m=rows_of(r)
        selected=left_only(a,m)
        count=int(selected.sum())
        want=r["nominal_unavailable_native_groups"].get("left_arm:NATIVE_ARM_HOLD",0)
        assert count==want and a["wrist_reach_allowed"][selected].all()
        assert a["native_marvin_tcp_target_mask"][selected,0].all()
        assert np.all(a["q_nominal_mask"][selected,7:])
        state=a["native_marvin_safety_code"][:,0]
        stats=Counter(codes.get(int(c),str(int(c))) for c in state[selected])
        runs=[]
        for c in set(state[selected]):
            where=np.flatnonzero(selected&(state==c))
            for group in np.split(where,np.flatnonzero((np.diff(where)!=1)
                    |(np.abs(np.diff(a["tick_ns"][where])-20_000_000)>1000)
                    |(np.diff(a["generation"][where])!=0)|(np.diff(a["segment"][where])!=0))+1):
                s,e=int(group[0]),int(group[-1])+1
                prev=s-1
                good_prefix=(s>0 and bool(a["physical_valid"][prev]) and
                     int(a["generation"][s])==int(a["generation"][prev]) and int(a["segment"][s])==int(a["segment"][prev])
                     and abs(int(a["tick_ns"][s])-int(a["tick_ns"][prev])-20_000_000)<=1000)
                runs.append({"reason":codes.get(int(c),str(int(c))),"first":s,"end_exclusive":e,"ticks":e-s,
                            "time_s":[a["tick_ns"][s]*1e-9,a["tick_ns"][e-1]*1e-9],"preceding_physics":good_prefix})
        out.append({"root":r["root"],"split":r["split"],"count":count,"reasons":dict(stats),
                    "runs":sorted(runs,key=lambda q:(q["first"],q["reason"]))})
    assert sum(r["count"] for r in out)==11163
    write_json(O/"failure-census.json",{"parent_sha256":file_sha(Z/"cohort-manifest.json"),"roots":out})
    print("census",[(r["root"],r["count"],r["reasons"]) for r in sorted(out,key=lambda r:-r["count"]) if r["count"]],flush=True)

