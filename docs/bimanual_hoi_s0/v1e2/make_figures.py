"""Plot measured curves from a V1-E.2 campaign directory."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = {"a": "#28577c", "b": "#588157", "c0": "#a84b32", "c1": "#8661a6", "b_focus": "#218f8b"}
LABELS = {"a": "A | Delta", "b": "B | Wrench-supervised Delta", "c0": "C0 | Rigid dynamics",
          "c1": "C1 | Rigid dynamics + residual", "b_focus": "B | D1 short-horizon fit"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def points(campaign):
    all_points = {}
    for folder in sorted(campaign.glob("fit[0-9]*_*")):
        if not folder.is_dir() or not (folder / "progress.json").exists():
            continue
        progress = read(folder / "progress.json")
        name = "b_focus" if folder.name.endswith("_b_focus") else progress["variant"]
        records = all_points.setdefault(name, {})
        initial = folder / "initial_development.json"
        if initial.exists() and (folder.name.startswith("fit1000") or name == "b_focus"):
            records[500 if name == "b_focus" else 0] = (read(initial), {})
        for step in progress["curve"]:
            tick = step["update"]
            path = folder / f"development_{tick:05d}.json"
            if path.exists():
                records[tick] = (read(path), step)
    return {name: sorted(items.items()) for name, items in all_points.items()}


def tracking_curve(campaign, output):
    measurements = points(campaign)
    fig, axes = plt.subplots(3, 2, sharex="col", figsize=(11, 9), layout="constrained")
    channels = (("object_position_mm", "Cube position P95 (mm)", 5., 8.),
                ("object_rotation_deg", "Cube rotation P95 (deg)", 8., 12.),
                ("keypoint_mm", "Hand landmark P95 (mm)", 6., 8.))
    for ax_row, (name, label, h1, h2) in zip(axes, channels, strict=True):
        for ax, horizon, gate in zip(ax_row, (1, 2), (h1, h2), strict=True):
            for variant, data in measurements.items():
                values = [(update, report["rollout"]["horizons"][str(horizon)]["world_model"]["all"][name]["p95"])
                          for update, (report, _) in data]
                values = [(update, value) for update, value in values if value is not None]
                if values:
                    x, y = zip(*values, strict=True)
                    ax.plot(x, y, label=LABELS[variant], color=COLORS[variant], marker="o", ms=4, lw=1.7)
            ax.axhline(gate, color="#60666a", ls="--", lw=1, alpha=.8)
            ax.set(ylabel=label, title=f"{horizon * 20} ms | held-out real rollout")
            ax.grid(axis="y", alpha=.2)
    for ax in axes[-1]:
        ax.set_xlabel("Measured optimizer steps")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Cube1 world model prediction on the development Replay")
    fig.savefig(output / "world_model_prediction.png", dpi=180)
    plt.close(fig)


def load_and_response(campaign, output):
    measurements = points(campaign)
    fig, axes = plt.subplots(2, 2, sharex="col", figsize=(11, 7), layout="constrained")
    for variant, data in measurements.items():
        for row, key in enumerate(("force_p95_n", "torque_p95_nm")):
            for side, linestyle in enumerate(("-", "--")):
                values = [
                    (step, report["rollout"]["one_step_wrench"]["loaded"][side].get(key))
                    for step, (report, _) in data if report["rollout"]["one_step_wrench"] is not None
                ]
                values = [(i, y) for i, y in values if y is not None]
                if values:
                    x, y = zip(*values, strict=True)
                    hand = "left" if side == 0 else "right"
                    short = "B D1" if variant == "b_focus" else variant.upper()
                    axes[row, 0].plot(x, y, label=f"{short} {hand}", color=COLORS[variant],
                                      ls=linestyle, marker="o", ms=3)
        for row, label in enumerate(("object_position", "object_rotation")):
            values = [(step, report["branch_gradient"]["horizons"]["4"]["groups"]["all"][label]["direction_agreement"])
                      for step, (report, _) in data if "branch_gradient" in report]
            values = [(i, y) for i, y in values if y is not None]
            if values:
                x, y = zip(*values, strict=True)
                axes[row, 1].plot(x, [100. * value for value in y], label="B D1" if variant == "b_focus" else variant.upper(),
                                  color=COLORS[variant], marker="o", ms=4)
    axes[0, 0].set(ylabel="Loaded force error P95 (N)", title="Measured per-hand wrench")
    axes[1, 0].set(ylabel="Loaded moment error P95 (N·m)", xlabel="Measured optimizer steps")
    axes[0, 1].set(ylabel="Translation direction agreement (%)", title="Matched 80 ms action response")
    axes[1, 1].set(ylabel="Rotation direction agreement (%)", xlabel="Measured optimizer steps")
    for ax in axes[:, 1]:
        ax.axhline(80., lw=1, ls="--", color="#60666a")
        ax.set_ylim(0, 100)
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.2)
    for ax in axes[0]:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, ncols=2, fontsize=8)
    fig.savefig(output / "wrench_and_gradient.png", dpi=180)
    plt.close(fig)


def policy_curve(campaign, output):
    summaries = sorted(campaign.glob("policy*/policy_summary.json"))
    for path in summaries:
        report = read(path)
        warmup = path.parent / "measured_critic_warmup.json"
        if warmup.exists():
            rows = read(warmup)["updates"]
            losses = [row.get("loss") for row in rows if row.get("loss") is not None]
            if losses:
                fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
                ax.plot(range(1, len(losses) + 1), losses, color="#588157", marker="o", ms=3)
                ax.set(xlabel="Real Critic optimizer steps", ylabel="Value fitting loss",
                       title="Critic fitted to measured current-policy returns")
                ax.grid(axis="y", alpha=.2)
                fig.savefig(output / f"{path.parent.name}_real_critic.png", dpi=180)
                plt.close(fig)
        physical = []
        updates = 0
        controls = report["initial_critic_collection"]["attempted_controls"]
        for stage in report.get("stages", []):
            for item in stage["iterations"]:
                controls += item["physical"]["attempted_controls"]
                updates += item.get("actor", {}).get("actor_optimizer_steps", 0)
                physical.append((controls, updates, item["physical"]["real_return"]))
        if not physical or not updates:
            continue
        fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
        ax.plot([p[0] for p in physical], [p[2] for p in physical], color="#28577c", marker="o", ms=4)
        ax.set(xlabel="New online physical controls (including Critic collection)",
               ylabel="Mean measured tracking return", title="Progressive policy pilot")
        ax.grid(axis="y", alpha=.2)
        fig.savefig(output / f"{path.parent.name}_real_learning.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tracking_curve(args.campaign, args.output)
    load_and_response(args.campaign, args.output)
    policy_curve(args.campaign, args.output)


if __name__ == "__main__":
    main()
