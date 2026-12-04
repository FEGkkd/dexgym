"""Plot measured training losses and independent Cube1 qualification."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    variants = {
        "ablation_v1_full": "Plain delta",
        "ablation_v1_structured": "Structured delta",
        "ablation_v1_hybrid-structured": "Hybrid structured",
        "hybrid_reuse_geometry_seed49": "Hybrid + landmarks",
        "paired_v2_24_seed49": "24-anchor causal fit",
        "angular_focused_64_seed49": "Angular response fit",
        "four_step_64_seed49": "4-step focused fit",
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    p, r, keypoint, loss = axes.flatten()
    metrics = (
        (p, "object_position_mm", (2, 5, 10), "Cube position P95 (mm)"),
        (r, "object_rotation_deg", (2, 5, 10), "Cube orientation P95 (°)"),
        (keypoint, "keypoint_mm", (2, 4, 8), "Hand landmark P95 (mm)"),
    )
    horizons = (1, 4, 8)
    for axis, _, thresholds, label in metrics:
        axis.plot(horizons, thresholds, color=".32", linestyle="--", label="Acceptance limit")
        axis.set(xlabel="Prediction horizon (control intervals)", ylabel=label, xticks=horizons)
        axis.grid(alpha=.2)
    for i, (directory, label) in enumerate(variants.items()):
        path = args.evidence / directory
        colors = plt.get_cmap("tab10")
        if (path / "initial_qualification.json").is_file():
            report = json.loads((path / "initial_qualification.json").read_text(encoding="utf-8"))
            steps = report["prediction"]["horizons"]
            for axis, metric, _, _ in metrics:
                observed = [steps[str(h)]["predictors"]["world_model"]["all"][metric]["p95"] for h in horizons]
                axis.plot(horizons, observed, marker="o", label=label, color=colors(i), alpha=.82)
        if (path / "metrics.jsonl").is_file():
            rows = (json.loads(line) for line in (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines())
            pairs = [(row["update"], row["wm_loss"]) for row in rows if row["phase"] == "wm_initial"]
            if pairs:
                x, values = zip(*pairs, strict=True)
                # Use medians of consecutive logged updates to suppress per-batch sampling noise.
                from statistics import median
                stride = 10
                loss.plot(x[stride - 1::stride],
                          [median(values[j:j + stride]) for j in range(0, len(values) - stride + 1, stride)],
                          label=label, color=colors(i))
    loss.set(xlabel="Cumulative replay optimizer updates", ylabel="WM objective (variant-specific scale)", yscale="log")
    loss.grid(alpha=.2)
    p.legend(fontsize=7)
    loss.legend(fontsize=7)
    fig.suptitle("Cube1 V1-E · True Warp replay and independent rollout prediction")
    fig.savefig(args.output, dpi=170)


if __name__ == "__main__":
    main()
