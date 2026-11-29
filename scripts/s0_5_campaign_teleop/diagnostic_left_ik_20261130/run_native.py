from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
import hashlib,json,subprocess,sys

old,out=map(Path,sys.argv[1:3])
workers=int(sys.argv[3])
def read(path):
    return json.loads(path.read_bytes())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,obj):
    pending=path.with_suffix(".pending")
    pending.write_text(json.dumps(obj,indent=2)+"\n")
    pending.replace(path)
def verified(info):
    p=Path(info["path"])
    if sha(p)!=info["sha256"]:
        raise ValueError(f"Hash mismatch for {p}")
    return p,read(p)
parent=old/"full/cohort-manifest.json"
frozen=read(parent)
expected={"planned_ticks":116613,"joint_valid_ticks":114532,"five_frame_candidates":110796,"roots":32,"partitions":308}
if (frozen["replayed_roots"]!=32 or frozen["original_hmb_totals"]!=expected
        or frozen["formal_coverage_credit"] or frozen["dynamic_penetration_limit_mm"]!=1.):
    raise ValueError("Expected intact signed 32-root diagnostic input")
jobs=[]
for split,num in (("Train",24),("Validation",8)):
    roots=frozen["splits"][split]["roots"]
    assert len(roots)==num and all(row["split"]==split for row in roots)
    for item in roots:
        _projected_path,projected=verified(item["reference"])
        original,raw=verified(projected["parent_reference"])
        prior_path,prior=verified(item["physical"])
        assert raw["root"]==prior["root"]==item["root"]
        assert raw["split"]==prior["split"]==item["split"]
        prior_receipt=original.parent.parent/"receipt.json"
        step=next(s for s in read(prior_receipt)["steps"] if s["name"]=="reference")
        assert step["exit"]==0 and step["command"][1].endswith("build_causal_native_rmb.py")
        base=out/"attempts"/item["root"].removeprefix("capture:")
        base.mkdir(parents=True,exist_ok=False)
        args=step["command"][2:]
        assert args[args.index("--root")+1]==item["root"]
        args[args.index("--out")+1]=str(base/"native")
        job={"root":item["root"],"split":split,"planned_ticks":raw["planned_ticks"],
             "partition_count":len(raw["partitions"]), "directory":str(base),
             "old_native":projected["parent_reference"],"old_projected":item["reference"],"old_physical":item["physical"],
             "initial_native_receipt_sha256":sha(prior_receipt),"reference_arguments":args}
        jobs.append(job)
        save(base/"job.json",job)
assert len({r["root"] for r in jobs})==32
assert sum(r["planned_ticks"] for r in jobs)==116613 and sum(r["partition_count"] for r in jobs)==308
save(out/"cohort-plan.json",{"parent":str(parent),"parent_sha256":sha(parent),"original_hmb_totals":expected,
     "scope":"DIAGNOSTIC_ONLY","native_margin_deg":5,"original_start_mapping":True,"jobs":jobs})
def execute(job):
    base=Path(job["directory"])
    t=perf_counter()
    cmd=[sys.executable,"-u",str(out/"build_native5.py"),str(base)]
    with (base/"native.log").open("x") as log:
        child=subprocess.run(cmd, stdout=log,stderr=subprocess.STDOUT,check=False)
    result={"command":cmd,"exit":child.returncode,"wall_seconds":perf_counter()-t,
            "log_sha256":sha(base/"native.log")}
    save(base/"native-step.json",result)
    return result
fail=0
with ThreadPoolExecutor(max_workers=workers) as pool:
    futures={pool.submit(execute,job):job for job in jobs}
    for f in as_completed(futures):
        job=futures[f]
        result=f.result()
        fail+=bool(result["exit"])
        print(job["split"],job["root"],result["exit"],f"{result['wall_seconds']:.1f}s",flush=True)
raise SystemExit(bool(fail))

