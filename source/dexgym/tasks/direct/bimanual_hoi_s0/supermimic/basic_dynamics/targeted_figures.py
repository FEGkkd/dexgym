"""Render E.4 figures and an exact-tape measured/predicted comparison video."""

import argparse
import json
from pathlib import Path

import numpy as np

from .targeted_evaluation import POSE_CHANNELS, POSE_LIMITS, digest, named_list, read_json


COLORS = ("#334155", "#1578a3", "#ae4b13", "#007a60", "#7562a5", "#a33c74", "#835722")
MARKERS = ("o", "s", "^", "D", "P", "v", "X")
ROLE_NAMES = dict(historical="Historical qualification", same_stage="Held-out episodes / same stage",
                  unseen_stage="Held-out episodes / unseen stage", development="Development")
POSE_TITLES = dict(zip(POSE_CHANNELS, ("Object position (mm)", "Object orientation (deg)", "42-keypoint max (mm)")))
EFFECT_CHANNELS = {"position_mm": "Position", "rotation_deg": "Orientation", "angular_velocity_rad_s": "Angular velocity"}
FNAME = (
    "contact_distribution_before_after", "right_contact_onset_angular_velocity", "paired_action_response_magnitude",
    "paired_action_response_direction", "factorial_training_comparison", "object_prediction_horizon_error",
    "independent_gradient_quality",
)


def _figure(rows, columns, height=None):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(rows, columns, figsize=(max(7, columns * 4.8), height or max(3.5, 2.8 * rows)),
                             squeeze=False, layout="constrained")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dee5ea", linewidth=.65)
        ax.set_axisbelow(True)
    return fig, axes


def _legend(ax):
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8)


def _missing(ax, note="No registered observations"):
    ax.text(.5, .5, note, transform=ax.transAxes, ha="center", va="center", color="#475569", fontsize=9)


def _role_items(report):
    return [(name, report["roles"][name]) for name in ROLE_NAMES if name in report["roles"]]


def _plot_interval(ax, x, estimate, *, color, marker, label=None):
    value = estimate.get("estimate")
    if value is None:
        return False
    confidence = estimate.get("ci95")
    if confidence is not None:
        ax.vlines(x, confidence[0], confidence[1], color=color, linewidth=1.2)
        ax.plot((x, x), confidence, linestyle="none", marker="_", color=color, markersize=4)
    ax.plot(x, value, color=color, marker=marker, label=label, linestyle="none", markersize=5)
    return True


def _contact_distribution(coverage):
    fig, (axes,) = _figure(1, 2)
    strata = ("ordinary", "left_stable", "right_stable", "bilateral_stable", "right_contact_onset", "contact_switch_or_release")
    labels = ("Ordinary", "Left stable", "Right stable", "Both stable", "Right onset", "Switch / release")
    x = np.arange(len(labels))
    width = .72 / max(1, len(coverage))
    fields = (("valid_windows", "Available H4 windows (%)"), ("actual_draws", "Actual H4 training draws (%)"))
    for ax, (field, title) in zip(axes, fields, strict=True):
        ax.set(title=title, ylim=(0, 100), xticks=x, xticklabels=labels)
        ax.tick_params(axis="x", labelrotation=26)
        for i, (name, data) in enumerate(coverage.items()):
            values = data.get("ordinary", data).get("horizons", {}).get("4", {}).get("strata", {})
            if not set(strata) <= set(values):
                if values:
                    raise ValueError(f"Unknown contact sampler strata for {name}: {sorted(values)}")
                continue
            count = np.asarray([values[group][field] for group in strata])
            if count.sum():
                ax.bar(x + (i - (len(coverage) - 1) / 2) * width, 100. * count / count.sum(), width,
                       label=f"{name} (n={count.sum():,})", color=COLORS[i % len(COLORS)],
                       hatch=("", "///", "..", "xx", "\\\\", "++", "oo")[i % len(COLORS)])
        if ax.has_data():
            _legend(ax)
        else:
            _missing(ax, "No H4 training-sampler receipt")
    fig.suptitle("Training replay coverage and realized draws")
    return fig


def _onset(report):
    cohorts = [(ROLE_NAMES[role], data["cohorts"].get("continuous", {}))
               for role, data in _role_items(report)]
    cold = report["roles"].get("unseen_stage", {}).get("cohorts", {}).get("cold_continuous")
    if cold:
        cohorts.append(("Unseen stage / cold start", cold))
    fig, axes = _figure(len(cohorts), 2, height=3.1 * len(cohorts))
    names = list(report["model_keys"])
    for (subtitle, cohort), (distribution, bias) in zip(cohorts, axes, strict=True):
        h1 = cohort.get("horizons", {}).get("1", {})
        group = h1.get("groups", {}).get("right_onset_first", {})
        rows = group.get("models", {})
        if group:
            subtitle += f"\n{group['scored_windows']} starts, {group['distinct_physical_episodes']} episodes"
        distribution.set_title(subtitle, fontsize=10, loc="left")
        distribution.set(ylabel="H1 angular-velocity change (rad/s)", xticks=np.arange(len(names)), xticklabels=names)
        bias.set_title("Magnitude bias · 95% episode CI", fontsize=10, loc="left")
        bias.set(ylabel="Predicted minus measured (rad/s)",
                 xticks=np.arange(len(names)), xticklabels=names)
        bias.axhline(0, color="#94a3b8", linewidth=1)
        for i, name in enumerate(names):
            stats = rows.get(name, {}).get("right_onset_delta_omega_rad_s", {})
            for offset, tag, style in ((-.14, "measured", "o"), (.14, "predicted", "^")):
                metrics = stats.get(f"{tag}_change_norm", {})
                if metrics.get("median") is not None:
                    distribution.vlines(i + offset, metrics["median"], metrics["p95"], color=COLORS[0 if tag == "measured" else i], alpha=.65)
                    distribution.plot(i + offset, metrics["median"], style, color=COLORS[0 if tag == "measured" else i],
                                      markerfacecolor="white" if tag == "measured" else COLORS[i])
            _plot_interval(bias, i, stats.get("bias_prediction_minus_measured", {}), color=COLORS[i], marker=MARKERS[i])
        for ax in (distribution, bias):
            ax.tick_params(axis="x", labelrotation=22)
            if not any(row.get("right_onset_delta_omega_rad_s", {}).get("measured_change_norm", {}).get("finite") for row in rows.values()):
                _missing(ax, "No deduplicated measured solver-endpoint onsets")
    fig.suptitle("Right-hand contact establishment\nOpen marker is measured, triangle is predicted. Bars span median to P95.")
    return fig


def _effects_figure(report, field):
    roles = _role_items(report)
    fig, axes = _figure(len(roles), len(EFFECT_CHANNELS))
    names = list(report["model_keys"])
    hands = ("left", "right", "coupled")
    for (role, data), panel in zip(roles, axes, strict=True):
        effects = data["cohorts"].get("contact_perturbed", {}).get("finite_interventions", {}).get("4", {}).get("all", {})
        for ax, (channel, label) in zip(panel, EFFECT_CHANNELS.items(), strict=True):
            counts = [effects.get(hand, {}).get(channel, {}).get("physical_pairs", 0) for hand in hands]
            ax.set(title=f"{ROLE_NAMES[role]}\n{label}", xticks=np.arange(len(hands)),
                   xticklabels=[f"{side.title()}\nN={n}" for side, n in zip(hands, counts, strict=True)])
            if field == "magnitude_ratio":
                ax.axhline(1, color="#94a3b8", linewidth=1, linestyle="--")
                ax.set(ylabel="Predicted / measured median", ylim=(0, None))
            else:
                ax.set(ylabel="Dominant-axis agreement", ylim=(0, 1.04))
            drawable = False
            for n, name in enumerate(names):
                printed = False
                for i, hand in enumerate(hands):
                    stats = effects.get(hand, {}).get(channel, {}).get("models", {}).get(name, {}).get(field, {})
                    good = _plot_interval(ax, i + (n - (len(names) - 1) / 2) * .105, stats, color=COLORS[n], marker=MARKERS[n],
                                          label=name if not printed else None)
                    printed |= good
                drawable |= printed
            if not drawable:
                _missing(ax, "No eligible matched interventions")
            _legend(ax)
    fig.suptitle("H4 matched physical command interventions | 95% physical-episode bootstrap CI")
    return fig


def _train_logs(paths):
    result = {}
    for name, path in paths.items():
        with Path(path).open(encoding="utf-8") as stream:
            result[name] = [json.loads(line) for line in stream if line.strip()]
    return result


def _factorial(training):
    fig, axes = _figure(2, 2, height=6.6)
    targets = (("Development score", "development", lambda r: r["score"]),
               ("Ordinary H4 object orientation P95 (deg)", "development", lambda r: r["ordinary_h4_p95"].get("object_rotation_deg")),
               ("Right onset angular-velocity P95 (rad/s)", "development", lambda r: r["onset"].get("angular_error_p95")),
               ("Cumulative fit time (s)", "train", lambda r: r["fit_seconds"]))
    for ax, (title, phase, metric) in zip(axes.flat, targets, strict=True):
        ax.set(title=title, xlabel="Additional World Model updates after D0-14k")
        for n, (name, records) in enumerate(training.items()):
            series = sorted((r["update"], metric(r)) for r in records if r["phase"] == phase and "update" in r)
            if series and any(value is not None for _, value in series):
                x, values = zip(*series, strict=True)
                ax.plot(x, [np.nan if value is None else value for value in values], color=COLORS[n % len(COLORS)],
                        marker=MARKERS[n % len(MARKERS)], markersize=4, label=name)
        if not ax.has_data():
            _missing(ax, "No completed metric rows")
        _legend(ax)
    fig.suptitle("Contact-targeted factorial arms | development and fit curves")
    return fig


def _horizons(report):
    roles = _role_items(report)
    fig, axes = _figure(len(roles), 3)
    horizons = (1, 2, 4, 8)
    for (role, data), panel in zip(roles, axes, strict=True):
        cohort = "continuous"
        archives = data["cohorts"].get(cohort, {}).get("archived_pose_all_groups", {})
        for k, (ax, channel) in enumerate(zip(panel, POSE_CHANNELS, strict=True)):
            ax.set(title=ROLE_NAMES[role], ylabel=POSE_TITLES[channel], xlabel="Control horizon", xticks=horizons)
            for i, name in enumerate(report["model_keys"]):
                values = [archives.get(name, {}).get(str(h), {}).get(channel, {}).get("p95") for h in horizons]
                if any(value is not None for value in values):
                    ax.plot(horizons, [np.nan if value is None else value for value in values], marker=MARKERS[i],
                            color=COLORS[i], label=name, linewidth=1.25, markersize=4)
            if not ax.has_data():
                _missing(ax)
            ax.plot(list(POSE_LIMITS), [value[k] for value in POSE_LIMITS.values()], color="#617487",
                    linewidth=1, linestyle="--", marker="_", label="Registered limits")
            _legend(ax)
    fig.suptitle("Locked continuous prediction | measured endpoint error P95")
    return fig


def _gradients(report):
    roles = _role_items(report)
    fig, axes = _figure(len(roles), 2)
    hands = ("left", "right", "all")
    for (role, data), panel in zip(roles, axes, strict=True):
        gradients = data["formal_local_gradients"]
        for ax, field, limit in zip(panel, ("direction_agreement", "cosine_median"), (.80, .70), strict=True):
            ax.set(title=f"{ROLE_NAMES[role]}\n{field.replace('_', ' ').capitalize()}", xticks=np.arange(6),
                   xticklabels=[f"{kind}\n{side.title()}" for kind in ("Position", "Orientation") for side in hands],
                   ylim=(-1.04 if field == "cosine_median" else 0, 1.07))
            ax.axhline(limit, color="#617487", linewidth=1, linestyle="--", label="Registered limit")
            for model_i, model in enumerate(report["model_keys"]):
                groups = gradients.get(model, {}).get("per_horizon", {}).get("4", {})
                labeled = False
                for channel_i, channel in enumerate(("object_position", "object_rotation")):
                    for hand_i, hand in enumerate(hands):
                        estimate = groups.get(hand, {}).get(channel, {}).get(field, {})
                        x = channel_i * len(hands) + hand_i + (model_i - (len(report["model_keys"]) - 1) / 2) * .105
                        labeled |= _plot_interval(ax, x, estimate, color=COLORS[model_i], marker=MARKERS[model_i],
                                                  label=model if not labeled else None)
                        if estimate.get("estimate") is not None and estimate.get("paired_windows", 0) < 24:
                            ax.plot(x, estimate["estimate"], "x", color="#111827", markersize=5)
            if not gradients:
                _missing(ax, "No separately locked local-gradient tape")
            _legend(ax)
    fig.suptitle("Independent H4 local gradients | 95% episode CI | × = fewer than 24 effective cases")
    return fig


def render_figures(args):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    report = read_json(args.evaluation)
    if len(report["model_keys"]) > len(COLORS) or not report["roles"]:
        raise ValueError("Figures expect one to seven registered models and at least one cohort role")
    source_paths = named_list(args.coverage)
    training_paths = named_list(args.training)
    coverage = {name: read_json(path) for name, path in source_paths.items()}
    training = _train_logs(training_paths)
    args.output.mkdir(parents=True, exist_ok=False)
    callbacks = (_contact_distribution, _onset, _effects_figure, _effects_figure, _factorial, _horizons, _gradients)
    inputs = ((coverage,), (report,), (report, "magnitude_ratio"), (report, "direction_agreement"),
              (training,), (report,), (report,))
    hashes = {}
    for name, callback, values in zip(FNAME, callbacks, inputs, strict=True):
        filename = args.output / f"{name}.png"
        with plt.rc_context({"font.size": 9, "axes.titleweight": "semibold", "figure.facecolor": "white"}):
            fig = callback(*values)
            fig.savefig(filename, dpi=175, facecolor="white", bbox_inches="tight", pad_inches=.12)
            plt.close(fig)
        hashes[filename.name] = digest(filename)
    manifest = dict(evaluation_sha256=digest(args.evaluation),
                    training={name: digest(path) for name, path in training_paths.items()},
                    coverage={name: digest(path) for name, path in source_paths.items()},
                    roles=list(report["roles"]), episodes_used_for_uncertainty=True,
                    matplotlib=matplotlib.__version__, files=hashes)
    (args.output / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    figures = commands.add_parser("figures", help="Export the seven preregistered plots from locked metrics")
    figures.add_argument("--evaluation", type=Path, required=True)
    figures.add_argument("--training", action="append", default=[], metavar="LABEL=TRAIN_JSONL")
    figures.add_argument("--coverage", action="append", default=[], metavar="LABEL=SAMPLER_JSON")
    figures.add_argument("--output", type=Path, required=True)
    video = commands.add_parser("video", help="Render measured and three frozen predictions on identical controls")
    video.add_argument("--qualification", type=Path, required=True)
    video.add_argument("--winner", help="Defaults to the locked qualification primary")
    video.add_argument("--tape", choices=("continuous", "cold_continuous"), default="continuous")
    video.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "figures":
        render_figures(args)
    else:
        from .targeted_video import render_comparison

        render_comparison(args.qualification, args.winner, args.output, args.tape)


if __name__ == "__main__":
    main()
