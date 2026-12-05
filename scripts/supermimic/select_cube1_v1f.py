"""Lock a V1-F policy using the recorded formal Native/Warp evaluations."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path


ITERATIONS = tuple(range(5000, 50001, 1500))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rank(item):
    error = item["normalized_pose_rmse"]
    if item["nominal_qualified"]:
        return (0, -item["perturbations_precision_pass"], error, -item["windows_3s_precision_pass"],
                -item["windows_1s_precision_pass"], -item["warp_completed"], item["iteration"])
    return (1, -item["native_controls"], error, item["iteration"])


def candidate(directory, iteration):
    completed = read(directory / "completed.json")
    native = read(directory / "evaluation.json")
    warp = read(directory / "warp_evaluation.json")
    if completed["iteration"] != iteration or native["backend"] != "Native MuJoCo" or native["gravity_g"] != 1.:
        raise ValueError(f"Wrong evaluation identity for {iteration}")
    full = native["full"]
    if full["start_frame"] != 0 or full["planned_control_intervals"] != 640:
        raise ValueError(f"Expected the full frame-zero Native evaluation for {iteration}")
    errors = (full["observed_time_metrics"] or {}).get("object", {})
    pos = errors.get("position_mm", {}).get("rms")
    rot = errors.get("rotation_deg", {}).get("rms")
    combined = (pos + rot) / 30. if pos is not None and rot is not None else 1.e9
    perturb = native["perturbations"]["cases"]
    qualified = full["complete"] and full["qualified_full_motion"] and full["observed_control_intervals"] == 640
    return dict(
        iteration=iteration, checkpoint_sha256=completed["checkpoint_sha256"],
        task_version=completed["task_version"], native_controls=full["observed_control_intervals"],
        nominal_complete=full["complete"], nominal_qualified=qualified, normalized_pose_rmse=combined,
        position_rmse_mm=pos, rotation_rmse_deg=rot, perturbations_total=len(perturb),
        perturbations_precision_pass=sum(bool(result["tracking_gate_pass"]) for result in perturb.values()),
        windows_3s_precision_pass=native["windows"]["150"]["precision_pass"],
        windows_1s_precision_pass=native["windows"]["50"]["precision_pass"],
        warp_completed=warp["complete_cases"], warp_cases=warp["fixed_start_count"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [candidate(args.run / "evaluations" / f"{iteration:05d}", iteration) for iteration in ITERATIONS]
    selected = min(rows, key=rank)
    checkpoint = args.run / f"checkpoint_{selected['iteration']:05d}.pt"
    with checkpoint.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != selected["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint differs from the evaluated artifact")
    payload = dict(
        candidate_checkpoints=len(rows), formally_complete=sum(row["nominal_complete"] for row in rows),
        formally_qualified=sum(row["nominal_qualified"] for row in rows), selection=selected,
        checkpoint=checkpoint.name, status="QUALIFIED_CANDIDATE" if selected["nominal_qualified"] else "DIAGNOSTIC",
        heldout_seed=20261205, heldout_cases=12, candidates=rows,
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, allow_nan=False, indent=2)
        stream.write("\n")
    print(json.dumps(selected, allow_nan=False))


if __name__ == "__main__":
    main()
