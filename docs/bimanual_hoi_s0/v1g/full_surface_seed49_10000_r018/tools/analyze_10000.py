"""Compute command and reward diagnostics from every observed control of the ten trials."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


SIDES = ("left", "right")
COSTS = ("action_rate", "action_acceleration", "wrist_residual", "finger_boundary", "hand_object_penetration")
WRIST_COLUMNS = {
    "requested_mm": "Requested translation (mm)",
    "issued_mm": "Issued translation (mm)",
    "requested_deg": "Requested rotation (deg)",
    "issued_deg": "Issued rotation (deg)",
    "projection_mm": "Requested-to-issued translation (mm)",
    "projection_deg": "Requested-to-issued rotation (deg)",
}


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def rotation_deg(a, b):
    cosine = np.einsum("...j,...j->...", a, b)
    cosine /= np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.rad2deg(2.0 * np.arccos(np.clip(np.abs(cosine), 0.0, 1.0)))


def pose_error(a, b):
    return np.linalg.norm(a[..., :3] - b[..., :3], axis=-1) * 1000., rotation_deg(a[..., 3:], b[..., 3:])


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"count": 0}
    return dict(count=len(x), mean=float(x.mean()), rmse=float(np.sqrt(np.mean(x * x))),
                p50=float(np.percentile(x, 50)), p95=float(np.percentile(x, 95)), max=float(x.max()))


def trial_series(path, expected_hash, reference_wrist, count, *, wrist_residual_weight):
    if sha256(path) != expected_hash:
        raise ValueError(f"Trace digest changed: {path}")
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["frame_index"], np.arange(count + 1))
        target = reference_wrist[z["frame_index"][1:]]
        request = z["requested_wrist_pose"].astype(np.float64)
        issued = z["issued_wrist_pose"].astype(np.float64)
        actual = z["actual_wrist_pose"][1:].astype(np.float64)
        request_mm, request_deg = pose_error(request, target)
        issued_mm, issued_deg = pose_error(issued, target)
        gap_mm, gap_deg = pose_error(request, issued)
        actual_mm, actual_deg = pose_error(actual, target)
        costs = {key: z[f"reward_cost_{key}"].astype(np.float64) for key in COSTS}
        object_reward = 0.65 * z["reward_object_tracking"].astype(np.float64)
        hand_reward = 0.35 * z["reward_hand_tracking"].astype(np.float64)
        net = z["reward"].astype(np.float64)
        np.testing.assert_allclose(object_reward + hand_reward - sum(costs.values()), net, atol=4e-6, rtol=0.)
        predicted_residual_cost = wrist_residual_weight / 12. * (
            np.square(request_mm / 20.).sum(axis=-1) + np.square(request_deg / 10.).sum(axis=-1)
        )
        valid = np.isfinite(predicted_residual_cost) & (object_reward + hand_reward > 0)
        np.testing.assert_allclose(predicted_residual_cost[valid], costs["wrist_residual"][valid],
                                   atol=4e-6, rtol=0.)
        return dict(requested_mm=request_mm, requested_deg=request_deg, issued_mm=issued_mm,
                    issued_deg=issued_deg, projection_mm=gap_mm, projection_deg=gap_deg,
                    actual_mm=actual_mm, actual_deg=actual_deg, position_mm=z["position_mm"][1:],
                    rotation_deg=z["rotation_deg"][1:], object_reward=object_reward,
                    hand_reward=hand_reward, total_reward=net,
                    **{f"cost_{key}": value for key, value in costs.items()})


def aggregate(series, prefix=None):
    if not series:
        return {"controls": 0}
    if prefix is None:
        packed = {key: np.concatenate([row[key] for row in series], axis=0) for key in series[0]}
    else:
        packed = {key: np.concatenate([row[key][:prefix] for row in series], axis=0) for key in series[0]}
    costs = {key: packed[f"cost_{key}"] for key in COSTS}
    wrists = {}
    for i, side in enumerate(SIDES):
        wrists[side] = {
            key: stats(packed[key][:, i]) for key in (*WRIST_COLUMNS, "actual_mm", "actual_deg")
        } | {
            "translation_request_at_least_90pct_fraction": float((packed["requested_mm"][:, i] >= 54.).mean()),
            "rotation_request_at_least_90pct_fraction": float(
                (packed["requested_deg"][:, i] >= np.rad2deg(0.9)).mean()),
            "translation_projection_over_1mm_fraction": float((packed["projection_mm"][:, i] > 1.).mean()),
            "rotation_projection_over_1deg_fraction": float((packed["projection_deg"][:, i] > 1.).mean()),
        }
    benefits = packed["object_reward"] + packed["hand_reward"]
    total_cost = sum(costs.values())
    return dict(
        controls=len(benefits), wrists=wrists,
        object_error={key: stats(packed[key]) for key in ("position_mm", "rotation_deg")},
        rewards={key: stats(packed[key]) for key in ("object_reward", "hand_reward", "total_reward")},
        costs={key: stats(value) for key, value in costs.items()},
        combined_action_cost=stats(costs["action_rate"] + costs["action_acceleration"] + costs["wrist_residual"]
                                   + costs["finger_boundary"]),
        total_cost=stats(total_cost),
        wrist_residual_cost_over_positive_track_reward=float(costs["wrist_residual"].sum() / benefits.sum())
        if benefits.sum() > 0 else None,
    )


def draw_chart(output, data, timestamps):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.2), sharex=True, layout="constrained")
    colors = ("#2166ac", "#b35806")
    observed = max((len(row["position_mm"]) for rows in data.values() for row in rows), default=0)
    end_time = timestamps[observed - 1] if observed else timestamps[-1]
    display_end = min(timestamps[-1], max(.2, 1.1 * end_time))

    def center(rows, key, channel=None):
        full = np.full((len(rows), len(timestamps)), np.nan)
        for i, row in enumerate(rows):
            values = row[key] if channel is None else row[key][:, channel]
            full[i, :len(values)] = values
        keep = np.isfinite(full).sum(axis=0) >= 3
        return timestamps[keep], np.nanmedian(full[:, keep], axis=0)

    for j, (backend, rows) in enumerate(data.items()):
        left, mid, right = axes[j]
        for axis, requested, issued, ylabel in (
            (left, "requested_mm", "issued_mm", "Wrist translation residual (mm)"),
            (mid, "requested_deg", "issued_deg", "Wrist rotation residual (deg)"),
        ):
            for side, color in enumerate(colors):
                for key, linestyle, label in ((requested, "--", "requested"), (issued, "-", "issued")):
                    x, y = center(rows, key, side)
                    axis.plot(x, y, linestyle, color=color, linewidth=1.1, label=f"{SIDES[side]} {label}")
            axis.set_ylabel(ylabel)
        rotation_axis = right.twinx()
        x, y = center(rows, "position_mm")
        position_line, = right.plot(x, y, color="#1b7837", linewidth=1.2, label="position")
        x, y = center(rows, "rotation_deg")
        rotation_line, = rotation_axis.plot(x, y, color="#762a83", linewidth=1.2, label="rotation")
        right.set_ylabel("Object position error (mm)")
        rotation_axis.set_ylabel("Object rotation error (deg)")
        left.set_title("Native MuJoCo" if backend == "native" else "MuJoCo Warp", loc="left", fontweight="bold")
        end_times = [timestamps[len(row["position_mm"]) - 1] for row in rows if len(row["position_mm"])]
        for axis in axes[j]:
            axis.grid(alpha=.2)
            axis.set_xlim(0., display_end)
            if end_times and np.median(end_times) < timestamps[-1]:
                axis.axvline(np.median(end_times), color="#666666", linestyle=":", linewidth=1.)
        if not j:
            left.legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
            right.legend(handles=[position_line, rotation_line], loc="upper right", fontsize=8, frameon=False)
    for axis in axes[-1]:
        axis.set_xlabel("Reference time (s)")
    fig.suptitle("V1-G at 6,000 updates · Median of at least three nominal trials")
    fig.savefig(output / "wrist_residual_and_tracking.png", dpi=165)
    plt.close(fig)


def analyze(run, *, plot=True):
    output = run / "evaluation_10000"
    report = json.loads((output / "nominal_evaluation.json").read_text(encoding="utf-8"))
    if (report["status"] != "COMPLETE" or {k: len(v) for k, v in report["nominal"].items()}
            != {"native": 5, "warp": 5}):
        raise ValueError("Expected all ten nominal trial receipts")
    identity = json.loads((run / "learner" / "manifest.json").read_text(encoding="utf-8"))["identity"]
    if identity["task_fingerprint"] != report["task_fingerprint"]:
        raise ValueError("Evaluation task fingerprint does not match the active run manifest")
    wrist_residual_weight = identity["reward"]["wrist_residual_weight"]
    input_path = run / "input" / "reference.npz"
    if sha256(input_path) != report["reference_sha256"]:
        raise ValueError("Evaluation reference SHA mismatch")
    with np.load(input_path, allow_pickle=False) as z:
        target = z["wrist_pose_ref"].astype(np.float64)
        timestamps = z["timestamps"][1:]

    all_series, rows, checks = {}, [], []
    for backend, trials in report["nominal"].items():
        series = all_series[backend] = []
        for row in trials:
            count = row["observed_control_intervals"]
            checks.append(count)
            item = dict(backend=backend, trial=row["trial"], observed_controls=count,
                        duration_s=row.get("actual_duration_s"), complete=row["complete"], precision_pass=row["pass"])
            failure = row.get("failure") or {}
            item.update(first_failure_frame=failure.get("frame_index"),
                        failure=json.dumps(failure, ensure_ascii=False, separators=(",", ":")))
            if count and row.get("trace_file"):
                data = trial_series(output / row["trace_file"], row["trace_sha256"], target, count,
                                    wrist_residual_weight=wrist_residual_weight)
                series.append(data)
                for key in ("position_mm", "rotation_deg"):
                    for statistic, value in stats(data[key]).items():
                        item[f"object_{key}_{statistic}"] = value
                item["mean_wrist_cost"] = stats(data["cost_wrist_residual"])["mean"]
                for i, side in enumerate(SIDES):
                    for key in WRIST_COLUMNS:
                        item[f"{side}_{key}_p95"] = stats(data[key][:, i]).get("p95")
            rows.append(item)

    prefix = min(checks)
    receipt = dict(iteration=report["iteration"], actor_sha256=report["actor_sha256"],
                   wrist_residual_weight=wrist_residual_weight,
                   reference_sha256=report["reference_sha256"], totals=report["nominal_totals"],
                   common_prefix_controls=prefix,
                   observed={key: aggregate(rows) for key, rows in all_series.items()},
                   common_prefix={key: aggregate(rows, prefix) for key, rows in all_series.items()} if prefix else {},
                   trials=rows)
    (output / "wrist_reward_diagnostics.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if plot:
        draw_chart(output, all_series, timestamps)
    print(json.dumps({key: receipt[key] for key in ("totals", "common_prefix_controls")}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--no-plot", action="store_true")
    args = cli.parse_args()
    analyze(args.run, plot=not args.no_plot)
