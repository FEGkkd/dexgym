"""Summarize one or more Cube1 run folders: 59-case robustness per milestone, failure clusters, contact use."""

import collections
import json
import sys
from pathlib import Path

import numpy as np


def tag(row):
    failure = row["failure"]
    if row["complete"]:
        return "ok"
    if failure and failure.get("dropped"):
        return "drop"
    if failure and (failure.get("rotation_error_deg") or 0) > 90:
        return "rot"
    return "pos"


for run in map(Path, sys.argv[1:]):
    for folder in sorted((run / "evaluations").iterdir()):
        path = folder / "robustness" / "robustness.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text())["cases"]
        groups = collections.OrderedDict()
        for row in rows:
            groups.setdefault(row["group"], []).append(row)
        complete = {g: sum(r["complete"] for r in rs) for g, rs in groups.items()}
        fails = [(r["end_frame"], tag(r)) for r in rows if not r["complete"]]
        hist = collections.Counter(f // 50 * 50 for f, _ in fails)
        held = np.mean([r["held"] / r["controls"] for r in rows])
        rot = np.median([r["rotation_deg_p50"] for r in rows])
        pos = np.median([r["position_mm_p50"] for r in rows])
        trace = np.load(folder / "native_full_actor.npz") if (folder / "native_full_actor.npz").exists() else None
        contact = ""
        if trace is not None:
            regions = np.asarray(trace["contact_fraction"]).reshape(-1, 2, 6) > 0
            contact = f" fingers/hand {regions[:, :, :5].sum(-1).mean(0).round(2).tolist()} palm {regions[:, :, 5].mean(0).round(2).tolist()}"
            # Jitter: frame-0 trace second differences, as a multiple of the reference's (1 = as smooth as the human).
            evaluation = folder / "evaluation.json"
            if evaluation.exists():
                smooth = json.loads(evaluation.read_text())["full"]["measured_smoothness"]
                ratio = (smooth["actual_object"]["angular_acceleration_rad_s2"]["rms"]
                         / smooth["reference_object"]["angular_acceleration_rad_s2"]["rms"])
                issued = np.asarray(trace["issued_finger_q"])
                contact += (f" | jitter: finger cmd d2 {np.abs(np.diff(issued, 2, axis=0)).mean() * 1e3:.1f} mrad,"
                            f" action rate rms {smooth['bounded_actor_action_rate_per_s']['rms']:.1f}/s,"
                            f" obj ang-acc x{ratio:.1f} ref")
        print(f"{run.name}@{folder.name}: total {sum(complete.values())}/59 {list(complete.values())} held {held:.3f} "
              f"rot_p50 {rot:.1f} pos_p50 {pos:.1f} | fails {dict(collections.Counter(t for _, t in fails))} "
              f"by frame {dict(sorted(hist.items()))}{contact}")
