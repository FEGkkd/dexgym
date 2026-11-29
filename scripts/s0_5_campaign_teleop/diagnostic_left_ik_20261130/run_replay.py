from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from time import perf_counter
import json,subprocess,sys

D,Z,X=map(Path,sys.argv[1:4])
n_workers=int(sys.argv[4])
if (Z/"native.exit").read_text().strip()!="0":
    raise ValueError("Cannot replay a partial native reference cohort")
plan=json.loads((Z/"cohort-plan.json").read_bytes())
jobs=plan["jobs"]
pilot={"capture:b63bc72d2e8b2ee395e966f6","capture:84d75398497941b2ac85b0f3"}
def run(job):
    base=Path(job["directory"])
    cmd=[sys.executable,"-u",str(Z/"screen_margin5.py"),str(base),str(D),str(X)]
    t=perf_counter()
    with (base/"mujoco.log").open("x") as out:
        proc=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,check=False)
    if proc.returncode:
        print(base.joinpath("mujoco.log").read_text()[-2500:],flush=True)
    return proc.returncode,perf_counter()-t
def run_group(group,workers):
    fail=0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(run,job):job for job in group}
        for f in as_completed(futures):
            job=futures[f]
            code,t=f.result()
            fail+=bool(code)
            print(job["split"],job["root"],code,f"{t:.1f}s",flush=True)
    return fail
if run_group([j for j in jobs if j["root"] in pilot],2):
    raise SystemExit(2)
print("Pilot complete. Continue with the same configuration for remaining roots.",flush=True)
if run_group([j for j in jobs if j["root"] not in pilot],n_workers):
    raise SystemExit(3)

