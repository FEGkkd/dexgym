"""Plot actual C0 logged loss and fixed-physical-holdout P95 results."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("metrics", "comparison", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--velocity-trial-after", type=int)
    args = cli.parse_args()
    records = [json.loads(line) for line in args.metrics.read_text().splitlines() if line]
    comparison = json.loads(args.comparison.read_text())
    checkpoints = list(comparison["checkpoints"].values())
    if args.output.exists():
        raise FileExistsError(args.output)

    paper, ink, subtle = "#ffffff", "#123248", "#576a77"
    colors, marks = ("#006b83", "#ad4426", "#495d6b", "#694e90"), ("o", "s", "^", "D")
    with plt.rc_context({"font.size": 10, "axes.labelcolor": ink, "axes.edgecolor": "#bbc9d0",
                         "text.color": ink, "figure.facecolor": paper, "axes.facecolor": paper,
                         "xtick.color": ink, "ytick.color": ink}):
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), layout="constrained")
        fig.suptitle("S0-5 C0 · World Model on 4,096 MuJoCo Warp environments",
                     x=.02, ha="left", fontweight="bold", fontsize=16)
        fig.set_constrained_layout_pads(w_pad=.15, h_pad=.12)
        history = axes[0]
        for ix, (field, label) in enumerate((("wm_loss", "Fit"), ("holdout/wm_loss", "Train holdout"))):
            points = [(int(row["iteration"]) + 1, float(row[field])) for row in records if row.get(field) is not None]
            if ix == 0 and args.velocity_trial_after:
                weighted = [(x, y) for x, y in points if x > args.velocity_trial_after]
                points = [(x, y) for x, y in points if x <= args.velocity_trial_after]
                if weighted:
                    steps, values = zip(*weighted, strict=True)
                    history.plot(steps, values, color=colors[3], marker=marks[3], markersize=4,
                                 linestyle="--", label="Fit · speed weight 1.5")
            if points:
                steps, values = zip(*points, strict=True)
                history.plot(steps, values, color=colors[ix], marker=marks[ix], linewidth=1.3, markersize=4,
                             linestyle="-" if ix == 0 else "--", label=label)
        history.set(title="Logged loss", xlabel="Completed outer iterations", ylabel="World Model loss, log scale",
                    yscale="log")
        history.grid(axis="y", alpha=.22)
        history.legend(loc="upper right", fontsize=9, frameon=False)

        horizon = ("1", "4", "8")
        keys = ("max_ten_tip_mm", "qd_max_rad_s")
        titles = ("Worst fingertip across ten", "Worst joint speed across 54 axes")
        units = ("P95 position error (mm)", "P95 speed error (rad/s)")
        for scope, key, title, unit in zip(axes[1:], keys, titles, units, strict=True):
            data = checkpoints[0]["numeric_gates"][key]
            scope.plot(list(range(3)), data, color=colors[2], marker=marks[2], linestyle=":", label="Gate")
            support = []
            for i, item in enumerate(checkpoints):
                observed = []
                for step in horizon:
                    summary = item["paired_numeric"][step]
                    value = summary["comparisons"]["wm"].get(key)
                    observed.append(value["p95"] if value else float("nan"))
                    support.append(summary["completed_cases"])
                kind = (0, 1, 3)[i % 3]
                scope.plot(list(range(3)), observed, color=colors[kind], marker=marks[kind], label=f'Iter. {item["outer_iterations"]}')
            scope.set_xticks(list(range(3)), horizon)
            scope.set(title=title, xlabel=f'Rollout horizon (steps) · n = {min(support)}–{max(support)}',
                      ylabel=unit, ylim=(0, None))
            scope.grid(axis="y", alpha=.22)
            scope.legend(loc="best", fontsize=9, frameon=False)
        fig.savefig(args.output, dpi=135, facecolor=paper)
        plt.close(fig)
    args.output.with_suffix(".manifest.json").write_text(json.dumps({
        "metrics_sha256": sha(args.metrics), "comparison_sha256": sha(args.comparison),
        "image_sha256": sha(args.output), "dpi": 135, "matplotlib": matplotlib.__version__,
        "semantics": "Recorded C0 loss without smoothing. P95 over supported same-command physical rollout windows. No interpolated observations.",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
