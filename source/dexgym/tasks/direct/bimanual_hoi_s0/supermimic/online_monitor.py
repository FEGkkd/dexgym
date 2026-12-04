"""Read the V1-F online run and publish its progress and evidence plots."""

import argparse
from datetime import datetime, timezone
import json
from math import isfinite
import os
from pathlib import Path
from statistics import fmean, median, quantiles
from time import sleep

COLORS = ("#0072B2", "#D55E00", "#008761", "#9D4A83", "#996600")
STYLES = ("-", "--", "-.", ":", "-")
MARKERS = ("o", "s", "^", "D", "v")
HEALTH_FIELDS = ("numerical_failure", "solver_overflow", "partial_interval", "command_infeasible",
                 "command_mismatch", "task_failure", "reference_end", "truncated")
HORIZONS = (1, 2, 4, 8, 16)


def field(record, dotted):
    for name in dotted.split("."):
        if not isinstance(record, dict):
            return None
        record = record.get(name)
    return record


def number(value):
    return value if type(value) in (int, float) and isfinite(value) else None


def ratio(numerator, denominator):
    if number(numerator) is None or number(denominator) is None or denominator <= 0:
        return None
    return numerator / denominator


def read_json(path):
    try:
        result = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _value: None)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return result if isinstance(result, dict) else {}


class TrainingLedger:
    """Read new whole records and reload the ledger on atomic resume replacement."""

    def __init__(self):
        self.rows = {}
        self.file_id = None
        self.offset = 0
        self.incomplete = False
        self.invalid = 0
        self.updated_utc = None

    def refresh(self, path):
        try:
            stream = path.open("rb")
        except FileNotFoundError:
            return
        with stream:
            stat = os.fstat(stream.fileno())
            file_id = stat.st_dev, stat.st_ino
            if self.file_id != file_id or self.offset > stat.st_size:
                self.rows.clear()
                self.offset = 0
                self.invalid = 0
                self.file_id = file_id
            stream.seek(self.offset)
            self.incomplete = False
            for line in stream:
                if not line.endswith(b"\n"):
                    self.incomplete = True
                    break
                self.offset += len(line)
                try:
                    row = json.loads(line, parse_constant=lambda _value: None)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    self.invalid += 1
                    continue
                iteration = row.get("iteration") if isinstance(row, dict) else None
                if type(iteration) != int or iteration <= 0:
                    self.invalid += 1
                    continue
                self.rows[iteration] = row
            self.updated_utc = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()


def read_evaluations(run, scheduled, done):
    """Only the trainer's completion marker establishes formal evaluation."""
    parent = run / "evaluations"
    records = {}
    for step in scheduled:
        folder = parent / f"{step:05d}"
        if step > done and not folder.exists():
            continue
        marker = read_json(folder / "completed.json")
        native = read_json(folder / "evaluation.json")
        warp = read_json(folder / "warp_evaluation.json")
        world = read_json(folder / "world_model_metrics.json")
        records[step] = ({"marker": marker, "native": native, "warp": warp, "world": world}
                         if marker.get("iteration") == step and native and warp and world else {})
    return records


def iteration_time(rows):
    durations = [number(row.get("iteration_seconds")) for row in rows]
    durations = [value for value in durations if value is not None and value >= 0]
    if not durations:
        return {"count": 0}
    p95 = quantiles(durations, n=100, method="inclusive")[94] if len(durations) >= 2 else durations[0]
    return dict(count=len(durations), mean_s=fmean(durations), p50_s=median(durations), p95_s=p95)


def progress(run, manifest, ledger, records, scheduled):
    learner = field(manifest, "identity.learner") or {}
    rows = sorted(ledger.rows.values(), key=lambda row: row["iteration"])
    last = rows[-1] if rows else {}
    step = last.get("iteration", 0)
    total = learner.get("max_iterations")
    prefill = read_json(run / "prefill.json")
    complete = [iteration for iteration, data in records.items() if data]
    evaluation = records[complete[-1]] if complete else {}
    latest_eval_native = field(evaluation, "native.full")
    latest_eval_warp = evaluation.get("warp")
    latest_review = field(evaluation, "marker.review")
    phase = "waiting_for_training_log"
    if not rows and prefill:
        phase = "prefill_complete"
    elif rows and step <= learner.get("wm_only_iters", 0):
        phase = "world_model_only"
    elif rows and last.get("actor_paused_for_model_repair"):
        phase = "actor_paused_for_model_repair"
    elif rows:
        phase = "online_joint_learning"
    if total and step >= total and all(item in complete for item in scheduled):
        phase = "recorded_schedule_complete"
    health = {name: sum(number(field(row, f"physical.{name}")) or 0 for row in rows)
              for name in HEALTH_FIELDS
              if any(number(field(row, f"physical.{name}")) is not None for row in rows)}
    return dict(
        updated_utc=datetime.now(timezone.utc).isoformat(),
        ledger_updated_utc=ledger.updated_utc, ledger_waiting_for_newline=ledger.incomplete,
        ledger_invalid_records=ledger.invalid, phase=phase, iteration=step, target_iterations=total,
        task_version=last.get("task_version", field(manifest, "identity.task_version")),
        num_envs=field(manifest, "identity.physical.num_envs"), imagination_horizon=learner.get("horizon"),
        updates={name: last.get(f"{name}_updates") for name in ("world_model", "actor", "critic")},
        training_counts=last.get("counts"), training_physics_events=health,
        prefill=prefill or None, latest_checkpoint=read_json(run / "latest_checkpoint.json") or None,
        throughput=dict(timing_all=iteration_time(rows), timing_recent=iteration_time(rows[-200:]),
                        last_attempted_intervals_per_s=last.get("attempted_intervals_per_second"),
                        latest_gpu=last.get("gpu"), elapsed_wall_s=last.get("wall_seconds")),
        formal_evaluation=dict(completed_iterations=complete,
                               due_iterations=[item for item, data in records.items() if not data],
                               next_scheduled_iteration=next((item for item in scheduled if item not in complete), None),
                               latest_native_full=latest_eval_native, latest_warp_batch=latest_eval_warp,
                               latest_review=latest_review, latest_model_prediction=field(evaluation, "world.prediction"),
                               latest_matched_return=field(evaluation, "world.reward_gap")),
    )


def plot_curves(ax, records, specs, *, checkpoints=False, scale=1., split_rewards=False):
    x = sorted(records)
    if not checkpoints and x:
        x = list(range(x[0], x[-1] + 1))
    boundaries = set()
    if split_rewards:
        versioned = sorted((step, row.get("task_version")) for step, row in records.items())
        boundaries = {right[0] for left, right in zip(versioned, versioned[1:]) if left[1] != right[1]}
        for step in sorted(boundaries):
            ax.axvline(step, linewidth=.8, linestyle=":", color="#536476")
    n = 0
    for index, (label, metric) in enumerate(specs):
        getter = (lambda row: field(row, metric)) if isinstance(metric, str) else metric
        y = [None if step in boundaries else number(getter(records.get(step, {}))) for step in x]
        if not any(value is not None for value in y):
            continue
        data = [float("nan") if value is None else scale * value for value in y]
        ax.plot(x, data, label=label, color=COLORS[index], linestyle=STYLES[index],
                marker=MARKERS[index] if checkpoints or len(x) == 1 else None,
                markersize=4, linewidth=1.35, alpha=.9)
        n += 1
    if not n:
        message = "Awaiting completed physical evaluation" if checkpoints else "Awaiting logged measurements"
        ax.text(.5, .5, message, ha="center", va="center", color="#536476", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
    return n


def panel(ax, title, ylabel, records, series, *, checkpoints=False, fraction=False, split_rewards=False):
    n = plot_curves(ax, records, series, checkpoints=checkpoints,
                    scale=100. if fraction else 1., split_rewards=split_rewards)
    ax.set_title(title, loc="left", fontweight="semibold")
    ax.set_ylabel(ylabel)
    if n:
        ax.legend(loc="best", frameon=False, ncol=2 if n >= 3 else 1)
        if fraction:
            ax.set_ylim(-2, 102)


def figures(plt, training, evaluations, output):
    def save(name, title, views):
        fig, axes = plt.subplots(len(views), 1, figsize=(9., 1.7 + 2.5 * len(views)), layout="constrained")
        if len(views) == 1:
            axes = [axes]
        try:
            fig.suptitle(title, x=.02, ha="left", fontsize=15, fontweight="bold")
            for ax, render in zip(axes, views, strict=True):
                ax.grid(True, linewidth=.6, alpha=.25)
                ax.set_axisbelow(True)
                render(ax)
            axes[-1].set_xlabel("Completed training iteration")
            temporary = output / f".{name}.png.tmp"
            fig.savefig(temporary, format="png", dpi=145)
            temporary.replace(output / f"{name}.png")
        finally:
            plt.close(fig)

    def view(title, unit, data, values, **kwargs):
        return lambda ax: panel(ax, title, unit, data, values, **kwargs)

    def precision(window):
        return lambda row: ratio(field(row, f"native.windows.{window}.precision_pass"),
                                 field(row, f"native.windows.{window}.count"))

    def as_flag(name):
        def get_flag(row):
            value = field(row, name)
            return int(value) if isinstance(value, bool) else None

        return get_flag

    save("training_return", "Training reward", [
        view("Measured training rollouts", "Reward / control", training, [
            ("Real mean", "physical.reward"),
            ("Object tracking component", "physical.object_tracking_reward"),
            ("Hand tracking component", "physical.hand_tracking_reward"),
        ], split_rewards=True),
        view("Imagination from real replay starts", "Discounted H16 return", training, [
            ("Training imagination", "policy.imagined_return"),
        ], split_rewards=True),
        view("Native 1g with frozen R0", "Reward / planned control", evaluations, [
            ("Observed return ÷ planned controls", lambda row: ratio(
                field(row, "native.frozen_r0_return.observed_sum"),
                field(row, "native.frozen_r0_return.planned_control_intervals"))),
        ], checkpoints=True),
    ])
    save("physical_success_rate", "Independent physical evaluation", [
        view("Native MuJoCo from reference frame zero", "Percent", evaluations, [
            ("Controls executed", "native.full.reference_coverage"),
            ("Complete episode", as_flag("native.full.complete")),
            ("Precision-qualified episode", as_flag("native.full.qualified_full_motion")),
        ], checkpoints=True, fraction=True),
        view("Fixed evaluation cohorts", "Percent of cases", evaluations, [
            ("Native 1-second precision", precision("50")),
            ("Native 3-second precision", precision("150")),
            ("Warp full remaining reference", lambda row: ratio(field(row, "warp.complete_cases"),
                                                                field(row, "warp.fixed_start_count"))),
        ], checkpoints=True, fraction=True),
    ])
    save("object_tracking_error", "Native Cube1 tracking over observed controls", [
        view(title, unit, evaluations, [
            (label, f"native.full.observed_time_metrics.object.{key}.{stat}")
            for label, stat in (("RMSE", "rms"), ("P95", "p95"))
        ], checkpoints=True)
        for title, unit, key in (("Object position", "Millimeters", "position_mm"),
                                 ("Object rotation", "Degrees", "rotation_deg"))
    ])
    save("world_model_prediction_error", "WM prediction on the independent Warp policy distribution", [
        view(title, unit, evaluations, [
            (f"H{span}", f"world.prediction.h{span}.{key}.p95") for span in HORIZONS
        ], checkpoints=True)
        for title, unit, key in (("P95 object position", "Millimeters", "object_position_mm"),
                                 ("P95 object rotation", "Degrees", "object_rotation_deg"),
                                 ("P95 hand keypoint", "Millimeters", "hand_keypoint_mm"))
    ])
    save("contact_participation", "Measured hand-object contact", [
        view("Training Warp: at least one loaded substep in a control interval", "Percent of controls", training, [
            (side.replace("both", "both hands").capitalize(), f"physical.contact_{side}")
            for side in ("left", "right", "both")
        ], fraction=True),
        view("Native full-episode prefix: loaded contact at 500 Hz", "Percent of solved substeps", evaluations, [
            (side.replace("both", "both hands").capitalize(), f"native.full.physical_quality.{side}_loaded_contact_ratio")
            for side in ("left", "right", "both")
        ], checkpoints=True, fraction=True),
    ])
    save("action_saturation", "Bounded action saturation", [
        view("Training Warp rollouts", "Percent", training, [
            ("Action components", "physical.action_saturation"),
            ("Wrist translation norms", "physical.wrist_translation_saturation"),
            ("Wrist rotation norms", "physical.wrist_rotation_saturation"),
        ], fraction=True),
        view("Native full-episode prefix", "Percent of components", evaluations, [
            ("Bounded actions", "native.full.physical_quality.bounded_saturation_fraction"),
        ], checkpoints=True, fraction=True),
    ])

    def versions(ax):
        labels = dict.fromkeys(row["task_version"] for row in training.values() if row.get("task_version"))
        indices = {label: index for index, label in enumerate(labels)}
        x = sorted(training)
        if x:
            x = list(range(x[0], x[-1] + 1))
        y = [indices.get(training.get(step, {}).get("task_version"), float("nan")) for step in x]
        ax.step(x, y, where="post", color=COLORS[0], linewidth=2)
        if len(x) == 1 and indices:
            ax.plot(x, y, marker="o", color=COLORS[0])
        ax.set_yticks(list(indices.values()), list(indices))
        ax.set_ylim(-.5, max(.5, len(indices) - .5))
        if not labels:
            ax.text(.5, .5, "Awaiting logged task version", ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([])

    save("reward_version_history", "Logged task and reward versions", [versions])
    save("training_throughput", "Training throughput and iteration time", [
        view("Actual control sampling over total iteration time", "Attempts / second", training, [
            ("Attempted physical control intervals", "attempted_intervals_per_second"),
        ]),
        view("Measured components", "Seconds / iteration", training, [
            ("Round total", "iteration_seconds"),
            ("Collection", "collection_seconds"),
            ("WM training", "wm_seconds"),
            ("Actor training", "policy.actor_seconds"),
            ("Critic training", "policy.critic_seconds"),
        ]),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Directory holding the training ledger")
    parser.add_argument("--output", type=Path, help="Default is the run directory's figures folder")
    parser.add_argument("--watch", type=float, metavar="SECONDS", help="Refresh when the source data changes")
    parser.add_argument("--status-only", action="store_true", help="Publish progress.json without plotting dependencies")
    args = parser.parse_args()
    if args.watch is not None and (not isfinite(args.watch) or args.watch <= 0):
        parser.error("--watch requires a positive refresh interval")
    plt = None
    if not args.status_only:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt

        plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    run = args.run
    output = args.output or run / "figures"
    output.mkdir(parents=True, exist_ok=True)
    ledger = TrainingLedger()
    previous = None
    try:
        while True:
            manifest = read_json(run / "manifest.json")
            ledger.refresh(run / "training_metrics.jsonl")
            total = field(manifest, "identity.learner.max_iterations") or 0
            scheduled = [value for value in manifest.get("planned_formal_evaluations", [])
                         if type(value) is int and 0 < value <= total]
            evaluations = read_evaluations(run, scheduled, max(ledger.rows, default=0))
            status = progress(run, manifest, ledger, evaluations, scheduled)
            # Wall timestamps are independent of the source content.
            signature = (ledger.file_id, ledger.offset, tuple(evaluations), tuple(
                step for step, report in evaluations.items() if report))
            if signature != previous and plt is not None:
                figures(plt, ledger.rows, evaluations, output)
            temporary = output / ".progress.json.tmp"
            temporary.write_text(json.dumps(status, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(output / "progress.json")
            if args.watch is None or status["phase"] == "recorded_schedule_complete":
                return
            previous = signature
            sleep(args.watch)
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
