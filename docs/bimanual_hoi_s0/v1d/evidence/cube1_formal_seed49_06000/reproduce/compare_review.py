"""Compare fixed Native MuJoCo 1g replay windows over matching frame indices."""
import argparse
import json
from pathlib import Path
from statistics import mean
import numpy as np

def read(path):
    return json.loads(path.read_text())

def trace(root, suffix):
    with np.load(root / f"native_{suffix}.npz", allow_pickle=False) as data:
        values = dict(data)
    if float(values["gravity_g"]) != 1.0:
        raise ValueError(f"{root}/{suffix} lacks 1g data")
    return values

def align(one, two):
    intervals = min(len(one["frame_index"]), len(two["frame_index"])) - 1
    count = intervals + 1
    if intervals < 1 or not np.array_equal(one["frame_index"][:count], two["frame_index"][:count]):
        raise ValueError("The compared rollouts have no matched non-reset reference steps")
    def rmse(values, field):
        row = values[field][1:count]
        if not np.isfinite(row).all():
            raise ValueError(f"Nonfinite aligned data in {field}")
        return float(np.sqrt(np.mean(np.square(row))))
    def errors(values):
        return dict(position_rmse_mm=rmse(values, "position_mm"), rotation_rmse_deg=rmse(values, "rotation_deg"))
    return dict(matched_intervals=intervals, before=errors(one), after=errors(two))

def health(data):
    active = (data["contact_fraction"] > 0).any(axis=-1)
    sampled = data["sampled_action"]
    return dict(observed_intervals=int(len(data["frame_index"]) - 1),
                contact_any_percent=100 * float(active.any(axis=1).mean()),
                contact_both_percent=100 * float(active.all(axis=1).mean()),
                finger_saturated_percent=100 * float((np.abs(sampled[..., :40]) >= .999).mean()),
                wrist_saturated_percent=100 * float((np.abs(sampled[..., 40:]) >= .999).mean()),
                peak_penetration_mm=(1000 * data["penetration_m"].max(axis=0)).tolist())

def compare(previous, current, before_policy="ppo"):
    base = read(previous / "native_replay.json")
    chosen = read(current / "native_replay.json")
    left, right = base["windows"], chosen["windows"]
    if [w["start"] for w in left] != [w["start"] for w in right]:
        raise ValueError("Fixed window start frames differ")
    details = []
    for old, new in zip(left, right, strict=True):
        start = new["start"]
        a = trace(previous, f"{start:04d}_{before_policy}")
        b = trace(current, f"{start:04d}_ppo")
        details.append(dict(start=start, matching=align(a, b), before=old[before_policy], after=new["ppo"], after_health=health(b)))
    prefix = {}
    for a, side, policy in ((base, "before", before_policy), (chosen, "after", "ppo")):
        windows = [w[policy] for w in a["windows"]]
        full = a["full_reference"][policy]
        prefix[side] = dict(window_count=len(windows), complete=sum(w["complete"] for w in windows),
                            precision_pass=sum(w["tracking_gate_pass"] for w in windows),
                            observed_full_seconds=full["actual_duration_s"], failure=full["failure"],
                            **{key: mean(row["matching"][side][key] for row in details)
                               for key in ("position_rmse_mm", "rotation_rmse_deg")})
    a = trace(previous, f"full_{before_policy}")
    b = trace(current, "full_ppo")
    return dict(summary=prefix, windows=details, matched_full=align(a, b), after_full_health=health(b))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = dict(previous_checkpoint=compare(args.previous, args.current),
                   zero_residual=compare(args.current, args.current, before_policy="zero"))
    output = args.output or args.current / "paired_diagnostics.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps({key: data["summary"] for key, data in payload.items()}, indent=2))

if __name__ == "__main__":
    main()
