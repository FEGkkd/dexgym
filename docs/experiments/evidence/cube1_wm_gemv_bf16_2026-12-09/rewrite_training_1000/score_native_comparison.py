"""Score the two matched 59-case Native assessment milestones."""

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

MILESTONES = (23500, 24000)


def read(path):
    return json.loads(path.read_text())


def final_losses(run):
    rows = [row for line in (run / "training_metrics.jsonl").open()
            if 23501 <= (row := json.loads(line))["iteration"] <= 24000]
    assert [row["iteration"] for row in rows] == list(range(23501,24001))
    values = np.array([row["world_model"]["wm_loss"] for row in rows])
    assert np.isfinite(values).all() and values.mean() > 0
    return float(values.mean())


def native(run, tick):
    folder = run / "evaluations" / f"{tick:05d}"
    physical = read(folder / "evaluation.json")["full"]
    cases = read(folder / "robustness" / "robustness.json")["cases"]
    assert Counter(case["group"] for case in cases) == {
        "multi_start": 23, "perturb_small": 12, "perturb_medium": 12, "perturb_large": 12,
    }
    schedule = [(c["group"],c["start"],c.get("offset_mm"),c.get("rotvec_deg")) for c in cases]
    with np.load(folder / "native_full_actor.npz",allow_pickle=False) as trace:
        q = trace["issued_finger_q"].astype(np.float64)
    return (dict(completions=sum(c["complete"] for c in cases),
                 rotation_p50_deg=float(np.median([c["rotation_deg_p50"] for c in cases])),
                 nominal_controls=physical["observed_control_intervals"],
                 nominal_complete=physical["complete"], tracking_gate=physical["tracking_gate_pass"]),
            schedule, q)


def compare(final):
    results = {}
    for tick in MILESTONES:
        a,x,qa=native(final/"A",tick)
        b,y,qb=native(final/"B",tick)
        assert x==y
        size=min(len(qa),len(qb))
        assert size>=3
        for mode,q in ((a,qa),(b,qb)):
            mode["finger_d2_mrad"] = 1000*float(np.abs(np.diff(q[:size],n=2,axis=0)).mean())
        deltas = {key: abs(a[key]-b[key]) for key in ("completions","rotation_p50_deg","finger_d2_mrad")}
        tests = dict(completions=deltas["completions"]<=3, rotation_median=deltas["rotation_p50_deg"]<=.3,
                     finger_smoothness=deltas["finger_d2_mrad"]<=2)
        results[tick]=dict(baseline=a,candidate=b,common_nominal_controls=size,deltas=deltas,passed=all(tests.values()))
    loss_a, loss_b=[final_losses(final/mode) for mode in "AB"]
    drift=abs(loss_b/loss_a-1)
    data=dict(milestones=results,baseline_wm_loss=loss_a,candidate_wm_loss=loss_b,wm_loss_relative_drift=drift,
              passed=all(row["passed"] for row in results.values()) and drift<=.05)
    (final/"native_training_gate.json").write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data,indent=2))
    return 0 if data["passed"] else 2


if __name__=="__main__":
    raise SystemExit(compare(Path(sys.argv[1])))
