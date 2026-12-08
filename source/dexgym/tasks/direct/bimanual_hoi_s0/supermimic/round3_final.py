"""Apply the Round 3 long-run acceptance criteria to real v2 replays."""

import argparse
from pathlib import Path

import numpy as np

from ..ppo_evaluate import TARGETS
from .online_training import write_json
from .round3_assessment import read


def quality(folder, row, controls):
    with np.load(folder / row["trace"], allow_pickle=False) as trace:
        frame_index = trace["frame_index"]
        finished = row["complete"] and row["survived"] == controls and np.array_equal(
            frame_index, np.arange(controls + 1)
        )
        position = trace["position_mm"][1:]
        rotation = trace["rotation_deg"][1:]
        object_metrics = {}
        if len(position) == len(rotation) == controls and np.isfinite(position).all() and np.isfinite(rotation).all():
            object_metrics = dict(position_rmse_mm=float(np.sqrt(np.mean(position**2))),
                                  rotation_rmse_deg=float(np.sqrt(np.mean(rotation**2))),
                                  position_p95_mm=float(np.percentile(position, 95)),
                                  rotation_p95_deg=float(np.percentile(rotation, 95)))
        depth = trace.get("penetration_m", np.empty((0, 3)))[:, 0]
        bounded = trace.get("bounded_action", np.empty((0, 52)))
        finger_saturation = float((abs(bounded[:, :40]) >= .999).mean()) if len(bounded) else 1.
        wrists = bounded[:, 40:].reshape(-1, 2, 2, 3)
        wrist_saturation = (
            float((np.linalg.norm(wrists, axis=-1) >= .999).mean(axis=(0, 1)).max()) if len(wrists) else 1.
        )
        over = depth > .003
        penetration = bool(len(depth) == controls and np.isfinite(depth).all()
                           and depth.max() <= .005 and not (over[:-2] & over[1:-1] & over[2:]).any())
        overflow, dropped = trace.get("overflow"), trace.get("dropped")
        numerics = (not row["numerical"] and overflow is not None
                    and overflow.shape == (row["survived"],) and not overflow.any())
        no_drop = (row["drops"] == 0 and dropped is not None
                   and dropped.shape == (row["survived"],) and not dropped.any())
    precision = all(object_metrics.get(name) is not None and object_metrics[name] <= limit
                    for name, limit in TARGETS.items())
    values = dict(complete=finished, no_drop=bool(no_drop), precision=precision,
                  penetration=penetration, numerics=bool(numerics),
                  saturation=max(finger_saturation, wrist_saturation) < .05)
    return dict(gates=values, passed=all(values.values()), controls=row["survived"], tracking=object_metrics,
                finger_saturation=finger_saturation, wrist_saturation=wrist_saturation)


def audit(path, floor_path):
    report, floor = read(path), read(floor_path)
    if (report["protocol"] != "round3-eval-v2" or floor["protocol"] != report["protocol"]
            or report["gravity_g"] != 1. or report["reference_sha256"] != floor["reference_sha256"]
            or report["cohort"] != floor["cohort"]):
        raise ValueError("Expected the same 1g v2 reference and perturbation cohort as the frozen floor")
    controls = report["physical"]["reference_control_intervals"]
    from ..assets import REMOTE_CONTROL_ASSET_ID

    scene = report["physical"]
    if (controls != 1232 or scene["collision_geom_count"] not in (165, 1)
            or floor.get("asset_id", REMOTE_CONTROL_ASSET_ID) != scene["asset_id"]):
        raise ValueError("Final Round 3 evaluation needs the full remote scene and a floor from the same collision model")
    results = {}
    for backend, nominal_count in (("native", 1), ("warp", 5)):
        actor = report["by_backend"][backend]["actor"]
        folder = path.parent / backend / "actor"
        nominal = [quality(folder, row, controls) for row in actor["nominal"][:nominal_count]]
        perturb = [quality(folder, row, controls) for row in actor["perturbations"]]
        windows = list(zip(actor["windows"], floor["by_backend"][backend]["windows"], strict=True))
        if len(windows) != 26 or any(a["start"] != b["start"] for a,b in windows):
            raise ValueError("The final windows must match the 26 frozen starts")
        counts = dict(nominal_qualified=sum(row["passed"] for row in nominal),
                      perturbation_qualified=sum(row["passed"] for row in perturb),
                      windows_at_least_floor=sum(a["survived"] >= b["survived"] for a,b in windows))
        attempts = nominal + perturb
        gates = dict(
            nominal=len(nominal) == nominal_count and counts["nominal_qualified"] == nominal_count
                    and (backend != "native" or actor["native_nominal_bitwise"]),
            perturbed=len(perturb) == 12 and counts["perturbation_qualified"] >= 10,
            every_completed_precise_and_clean=all(row["passed"] for row in attempts if row["gates"]["complete"]),
            numerical_and_solver_health=all(row["gates"]["numerics"] for row in attempts)
                                        and not any(a["numerical"] for a,_ in windows),
            windows=counts["windows_at_least_floor"] == len(windows),
        )
        results[backend] = dict(gates=gates, counts=counts, nominal=nominal, perturbations=perturb)
    return dict(status="PASS" if all(all(row["gates"].values()) for row in results.values()) else "FAIL",
                by_backend=results, reference_sha256=report["reference_sha256"],
                checkpoint_sha256=report["checkpoint_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evaluation", "floor", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, audit(args.evaluation, args.floor))


if __name__ == "__main__":
    main()
