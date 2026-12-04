"""Render the six V1-E.3 plots from actual training and qualification evidence."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HORIZONS = (1, 2, 4, 8, 16, 32)
TRACKING = ("object_position_mm", "object_rotation_deg", "keypoint_mm")
METRICS = {
    "object_position_mm": "Object position (mm)", "object_rotation_deg": "Object rotation (deg)",
    "keypoint_mm": "Hand keypoint (mm)", "finger_position_rad": "Finger position (rad)",
    "finger_velocity_rad_s": "Finger velocity (rad/s)", "object_linear_velocity_m_s": "Object linear velocity (m/s)",
    "object_angular_velocity_rad_s": "Object angular velocity (rad/s)",
}
GATES = {"object_position_mm": (2., 5., 10.), "object_rotation_deg": (2., 5., 10.),
         "keypoint_mm": (2., 4., 8.)}
CONTACT_GROUPS = ("all", "start_left", "start_right", "start_both", "start_none", "contact_switch", "event/sliding",
                  "event/establishment", "event/release", "distribution/cold_start")
GRADIENT_GROUPS = ("all", "left", "right", "multi", "coupled")
CHANNELS = ("object_position", "object_rotation")
OUTPUTS = (
    "world_model_training_loss.png", "world_model_prediction_curves.png", "world_model_horizon_error.png",
    "world_model_contact_groups.png", "world_model_gradient_quality.png", "world_model_data_scaling.png",
)
COLORS = ("#15616d", "#d45b1d", "#545ea8", "#657961", "#af3b66", "#4c657f")


def _num(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(value, statistic="p95"):
    return _num(value.get(statistic) if isinstance(value, dict) else value)


def _points(items, x, y):
    points = [(a, b) for row in items if (a := _num(x(row))) is not None and (b := _num(y(row))) is not None]
    return tuple(zip(*points, strict=True)) if points else ()


def _annotation(ax, message):
    ax.text(.5, .5, message, ha="center", va="center", transform=ax.transAxes, fontsize=10,
            color="#566276", wrap=True)


def _comparison(report, cohort):
    data = report.get("prediction", report)
    if cohort == "stress" and "contact_stress" in data:
        return data["contact_stress"]
    if cohort in data:
        return data[cohort]
    if cohort in report:
        return report[cohort]
    return data if "horizons" in data and cohort in ("continuous", data.get("cohort")) else {}


def _groups(report, horizon, cohort):
    data = _comparison(report, cohort)
    row = data.get("horizons", data).get(str(horizon), {})
    predictors = row.get("predictors", row.get("groups", row.get("metrics", row)))
    return predictors.get("world_model", predictors)


def _group_value(report, horizon, cohort, group, metric):
    return _metric(_groups(report, horizon, cohort).get(group, {}).get(metric))


def _gradient_row(report, horizon, group, channel, regime):
    if regime == "finite_contact_change" and "finite_intervention" in report:
        name = "contact_switch" if group == "all" else f"switch_{group}"
        return report["finite_intervention"].get(str(horizon), {}).get(name, {}).get("channels", {}).get(channel, {})
    data = report.get("gradient", report.get("gradients", report)) or {}
    row = data.get("horizons", data).get(str(horizon), {})
    bucket = row.get(regime, row) if regime == "smooth" else row.get(regime, {})
    return bucket.get("groups", bucket.get("metrics", bucket)).get(group, {}).get(channel, {})


def _loss_rows(rows, phase):
    return sorted((row for row in rows if row.get("phase") == phase), key=lambda row: row.get("update", -1))


def _series(ax, line, label, color, *, style="-", marker=None):
    if line:
        ax.plot(*line, color=color, ls=style, marker=marker, label=label, lw=1.8, ms=4)
        return True
    return False


def _finish(fig, axes, title, subtitle, *, legend=None):
    fig.suptitle(title, fontweight="bold", x=.055, ha="left", fontsize=18, y=.979, va="top")
    fig.text(.055, .92, subtitle, color="#566276", ha="left", va="top", fontsize=9)
    if legend is not None:
        handles, labels = legend
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.055, .875),
                   frameon=False, fontsize=8, ncol=len(labels), columnspacing=1.3, borderaxespad=0)
    for ax in np.asarray(axes).flatten():
        ax.grid(axis="y", color="#dfe6eb", alpha=.8)
        ax.set_axisbelow(True)
        for key in ("top", "right"):
            ax.spines[key].set_visible(False)
    fig.tight_layout(rect=(.025, .02, .985, .83 if legend else .87))


def _legend(ax, columns=2):
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, frameon=False, fontsize=8, ncol=columns, loc="best")


def _training_figure(plt, models):
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    found = [False] * 4
    for model in models:
        label, color = model["label"], model["color"]
        train, dev = (_loss_rows(model["training"], phase) for phase in ("train", "development"))
        for ax, target, key, index in zip(axes.flat, (train, dev, dev, train),
                                         ("wm_loss", "object_position_mm", "development_score", "supervised_positions"),
                                         range(4), strict=True):
            score = (lambda row: row.get("p95", {}).get("4", {}).get(key)) if index == 1 else lambda row: row.get(key)
            found[index] |= _series(ax, _points(target, lambda row: row.get("update"), score),
                                    label, color)
        for key in sorted({key for row in train for key in row if key.startswith("state_loss/")}):
            _series(axes[0, 0], _points(train, lambda row: row.get("update"), lambda row: row.get(key)),
                    "_nolegend_", color, style=":")
    for ax, title, present in zip(axes.flat, ("WM training loss", "Development H4 position P95 (mm)", "Development selection score",
                                             "Cumulative supervised positions"), found, strict=True):
        ax.set(title=title, xlabel="WM optimizer updates")
        if not present:
            _annotation(ax, "No recorded samples for this metric")
        _legend(ax)
    _finish(fig, axes, "World model training", "Dotted traces are the recorded state-loss components. Supervised positions include replay reuse.")
    return fig


def _development_figure(plt, models):
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(3, 3, figsize=(15, 10))
    styles = ("-", "--", "-.", ":", "-", "--")
    for (field, title), ax in zip(METRICS.items(), axes.flat):
        plotted = False
        for model in models:
            rows = _loss_rows(model["training"], "development")
            for index, horizon in enumerate(HORIZONS[:5]):
                points = _points(rows, lambda row: row.get("update"), lambda row: _metric(
                    row.get("p95", {}).get(str(horizon), {}).get(field)))
                plotted |= _series(ax, points, f"{model['label']} · H{horizon}", model["color"],
                                   style=styles[index], marker="o" if horizon == 16 else None)
        ax.set(title=title, xlabel="WM optimizer updates", ylabel="Development P95")
        if not plotted:
            _annotation(ax, "Metric unavailable in development log")
    for ax in axes.flat[len(METRICS):]:
        ax.axis("off")
    colors = [Line2D([0], [0], color=model["color"]) for model in models]
    horizons = [Line2D([0], [0], color="#47566a", ls=style, marker="o" if horizon == 16 else None)
                for style, horizon in zip(styles[:5], HORIZONS[:5], strict=True)]
    legend = colors + horizons, [model["label"] for model in models] + [f"H{h}" for h in HORIZONS[:5]]
    _finish(fig, axes, "Held-out development prediction", "Fixed development windows, 20 ms per predicted control interval.",
            legend=legend)
    return fig


def _horizon_figure(plt, models):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for series, cohort in zip(axes, ("continuous", "stress"), strict=True):
        for ax, field in zip(series, TRACKING, strict=True):
            plotted = False
            for model in models:
                vals = [(h, v) for h in HORIZONS if (v := _group_value(model["prediction"], h, cohort, "all", field)) is not None]
                plotted |= _series(ax, tuple(zip(*vals, strict=True)) if vals else (), model["label"], model["color"], marker="o")
            ax.plot((1, 4, 8), GATES[field], ls="--", color="#8c5258", marker="_", label="Formal limits", lw=1.2)
            if not plotted:
                _annotation(ax, "No independent forecast rows")
            ax.set(xscale="log", ylabel="P95", title=f"{cohort.capitalize()} · {METRICS[field]}", xlabel="Control steps")
            ax.set_xticks(HORIZONS, labels=HORIZONS)
    _finish(fig, axes, "Independent prediction by horizon", "Measured Warp prediction errors. One control interval is 20 ms.",
            legend=axes[0, 0].get_legend_handles_labels())
    return fig


def _contact_figure(plt, models):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8))
    slots = np.arange(len(CONTACT_GROUPS))
    width = .8 / max(1, len(models))
    for ax, field in zip(axes, TRACKING, strict=True):
        any_data = False
        for index, model in enumerate(models):
            cohort = "stress" if _comparison(model["prediction"], "stress") else "continuous"
            groups = _groups(model["prediction"], 4, cohort)
            for tick, group in enumerate(CONTACT_GROUPS):
                row = groups.get(group, {}).get(field, {})
                score = _metric(row)
                if score is None:
                    continue
                any_data = True
                offset = slots[tick] + (index - (len(models) - 1) / 2.) * width
                ax.bar(offset, score, width=.94 * width, color=model["color"], label=f"{model['label']} ({cohort})"
                       if tick == next((i for i, k in enumerate(CONTACT_GROUPS)
                                        if _metric(groups.get(k, {}).get(field, {})) is not None), -1) else "_nolegend_")
                if isinstance(row, dict) and _num(row.get("count")) is not None:
                    ax.annotate(str(row["count"]), (offset, score), xytext=(0, 3), textcoords="offset points",
                                rotation=90, fontsize=7, ha="center")
        ax.set(title=METRICS[field], ylabel="Four-step P95")
        ax.set_xticks(slots, labels=[name.replace("_", " ") for name in CONTACT_GROUPS], rotation=42, ha="right")
        if not any_data:
            _annotation(ax, "No H4 contact group evidence")
        _legend(ax)
    _finish(fig, axes, "Physical contact distributions", "Labels above bars give evaluated samples when available. Blank groups have no measured evidence.")
    return fig


def _gradient_figure(plt, models):
    fig, axes = plt.subplots(2, 5, figsize=(21, 7))
    measures = ("direction_agreement", "cosine_median", "compared", "relative_magnitude_error_median", "positive_dot_fraction")
    references = (.8, .7, 24, None, None)
    labels = ("Direction agreement", "Median cosine", "Effective responses", "Relative magnitude error", "Positive dot fraction")
    x = np.arange(len(GRADIENT_GROUPS))
    for band, channel in enumerate(CHANNELS):
        for ax, key, threshold, label in zip(axes[band], measures, references, labels, strict=True):
            plotted = False
            for model in models:
                for regime, marker in (("smooth", "o"), ("finite_contact_change", "x")):
                    values = [(i, v) for i, group in enumerate(GRADIENT_GROUPS) if (
                        v := _num(_gradient_row(model["gradient"], 4, group, channel, regime).get(key))) is not None]
                    if values:
                        plotted = True
                        ax.scatter(*zip(*values, strict=True), marker=marker, s=43, color=model["color"],
                                   label=f"{model['label']} · {'smooth' if regime == 'smooth' else 'contact change'}")
            if threshold is not None:
                ax.axhline(threshold, ls="--", color="#8c5258", lw=1.2)
            ax.set(title=f"{channel.replace('_', ' ')} · {label}")
            ax.set_xticks(x, labels=GRADIENT_GROUPS)
            if not plotted:
                _annotation(ax, "No independent matched response rows")
            _legend(ax, columns=1)
    _finish(fig, axes, "Matched action response quality", "Four-step raw-action gradient. Finite contact changes are shown separately from local smooth derivatives.")
    return fig


def _scaling_figure(plt, models):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, field in zip(axes, TRACKING, strict=True):
        plotted = False
        for model in models:
            for row in model["scaling"]:
                count = _num(row.get("new_distinct_valid_training_controls"))
                error = _metric(row.get("h4_p95", {}).get(field))
                if count is None or count < 0 or error is None:
                    continue
                ax.scatter(count / 1e6, error, color=model["color"], marker="o",
                           label=model["label"] if model["label"] not in ax.get_legend_handles_labels()[1] else "_nolegend_")
                updates = _num(row.get("wm_optimizer_updates"))
                if updates is not None:
                    ax.annotate(f"{updates:,} upd.", (count / 1e6, error), xytext=(4, 4), textcoords="offset points",
                                fontsize=7, color=model["color"])
                plotted = True
        ax.set(title=METRICS[field], xlabel="Distinct newly measured train controls (millions)", ylabel="Independent H4 P95")
        if not plotted:
            _annotation(ax, "No registered physical data scaling measurements")
        _legend(ax)
    _finish(fig, axes, "Measured data and prediction accuracy",
            "Each point is a recorded run. Replayed positions or additional optimizer updates do not increase unique physical data.")
    return fig


def generate(manifest_path, output):
    """Read registered paths only; missing metrics produce explicit gaps."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    source, output = Path(manifest_path), Path(output)
    manifest = _json(source)
    directories, missing = [], []
    for i, row in enumerate(manifest["models"]):
        label = str(row["label"])

        def read_path(key, *, lines=False):
            raw = row.get(key)
            if raw is None:
                missing.append(f"{label}/{key}")
                return [] if lines else {}
            path = source.parent / raw
            if not path.is_file():
                raise FileNotFoundError(path)
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if lines else _json(path)

        report = read_path("prediction_report")
        which = row.get("qualification_model", label)
        prediction = report.get("models", {}).get(which, {}).get("predictions", {}) if "models" in report else report
        if "models" in report and not prediction:
            missing.append(f"{label}/qualification_model={which}")
        shared_gradient = read_path("gradient_report") if row.get("gradient_report") is not None else report
        model_gradient = shared_gradient.get("models", {}).get(which, {}).get("gradients")
        if model_gradient:
            shared_gradient = {"gradients": model_gradient}
        elif "primary" in shared_gradient and which != shared_gradient["primary"]:
            shared_gradient = {}
            missing.append(f"{label}/matched_action_gradients")
        directories.append(dict(label=label, color=COLORS[i % len(COLORS)], training=read_path("training_log", lines=True),
                                prediction=prediction, gradient=shared_gradient,
                                scaling=row.get("scaling", [])))
    if not directories:
        raise ValueError("Supply at least one registered model")
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlepad": 9, "figure.facecolor": "white",
                         "axes.labelcolor": "#273749", "xtick.color": "#47566a", "ytick.color": "#47566a"})
    functions = (_training_figure, _development_figure, _horizon_figure, _contact_figure, _gradient_figure, _scaling_figure)
    for name, fn in zip(OUTPUTS, functions, strict=True):
        figure = fn(plt, directories)
        figure.savefig(output / name, dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(figure)
    receipt = dict(source_manifest=str(source), figures=list(OUTPUTS), missing_input_roles=missing,
                   development_qualification_separate=True, physical_scaling_denominator="distinct measured training controls")
    (output / "figure_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(generate(args.manifest, args.output)))


if __name__ == "__main__":
    main()
