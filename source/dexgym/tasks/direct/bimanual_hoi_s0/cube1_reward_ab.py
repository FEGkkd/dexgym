"""Run a paired, fixed-budget Cube1 object-reward ablation and 1g evaluation."""

import argparse
import csv
from dataclasses import asdict
import gc
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .assets import load_object_asset
from .baseline_3000 import GRAVITY_RAMP
from .cube1_tracking import HORIZON, ROLLOUT, SEED, SMALL_UPDATES, SMALL_WORLDS, diagnostics, make_env, replay_pilot, write
from .mdp import RewardConfig
from .ppo_evaluate import TARGETS
from .reference.cube1 import load_cube1_reference


UPDATES = 100
ADDITIVE_WEIGHTS = (.35, .45, .10, .10)
CHANNELS = ("position", "rotation", "linear_velocity", "angular_velocity")


def shared_starts(qualification, reference):
    archive = json.loads(qualification.read_text())
    sets = []
    for backend in ("native", "warp"):
        report = archive[backend]
        if (report["status"] != "PASS" or report["reference_sha256"] != reference.sha256
                or report["total_frames"] != reference.num_states):
            raise ValueError(f"Expected successful {backend} qualification for the selected Cube1 clip")
        sets.append({row["index"] for row in report["rows"] if row["eligible"]})
    starts = np.asarray(sorted(sets[0] & sets[1]), dtype=np.int64)
    if 0 not in starts or np.count_nonzero(starts + HORIZON < reference.num_states) < 6:
        raise ValueError("The paired test requires six qualified windows and the frame-zero start")
    return starts


def run_arm(asset, reference, starts, output, reward_config):
    output.mkdir()
    write(output / "reward_config.json", asdict(reward_config))
    env = make_env(asset.load_model(), reference, starts, SMALL_WORLDS, 0., reward_config=reward_config)
    warm = diagnostics(env, output / "warm", SMALL_WORLDS, SMALL_UPDATES, exercise_gravity=True)
    del env
    gc.collect()
    torch.cuda.empty_cache()
    print(f"{output.name}: updates {SMALL_UPDATES}/{UPDATES}, continuing at 1g", flush=True)
    env = make_env(asset.load_model(), reference, starts, SMALL_WORLDS, 1., reward_config=reward_config)
    stable = diagnostics(env, output / "normal_gravity", SMALL_WORLDS, UPDATES - SMALL_UPDATES,
                         exercise_gravity=False, resume=output / "warm/latest.pt", prior_updates=SMALL_UPDATES)
    del env
    gc.collect()
    torch.cuda.empty_cache()

    metrics = dict(reward_config=asdict(reward_config), warm=warm, normal_gravity=stable)
    write(output / "training_summary.json", metrics)
    replay = replay_pilot(asset, reference, starts, output / "normal_gravity/latest.pt", output,
                         reward_config=reward_config)
    results = [row["ppo"] for row in replay["windows"]] + [replay["full_reference"]["ppo"]]
    if any(row["numerical_failure"] or row["clock_discontinuities"] or row["mid_episode_resets"] for row in results):
        raise RuntimeError(f"Invalid physical evaluation for {output.name}")
    print(f"{output.name}: {UPDATES}/{UPDATES} complete, wrote independent 1g replay", flush=True)
    return metrics, replay


def equal_prefix_rows(output, baseline, additive):
    if [row["start"] for row in baseline] != [row["start"] for row in additive]:
        raise ValueError("1g windows must use the same fixed starts")
    rows = []
    for control, candidate in zip(baseline, additive, strict=True):
        start = control["start"]
        one = control["ppo"]
        two = candidate["ppo"]
        common = min(one["observed_control_intervals"], two["observed_control_intervals"])
        if common < 1:
            raise RuntimeError(f"No physical steps available for paired errors at frame {start}")
        results = []
        for arm, metrics in (("product", one), ("weighted_sum", two)):
            with np.load(output / arm / f"native_{start:04d}_ppo.npz", allow_pickle=False) as trace:
                if not np.array_equal(trace["frame_index"][1:common + 1], np.arange(start + 1, start + common + 1)):
                    raise ValueError("The matched traces do not share their reference indices")
                position, rotation = (trace[key][1:common + 1] for key in ("position_mm", "rotation_deg"))
                if not np.isfinite(position).all() or not np.isfinite(rotation).all():
                    raise RuntimeError("Paired trace contains non-finite tracking errors")
                results.append(dict(position_rmse_mm=float(np.sqrt(np.mean(position ** 2))),
                                    rotation_rmse_deg=float(np.sqrt(np.mean(rotation ** 2))),
                                    observed_steps=metrics["observed_control_intervals"],
                                    complete=metrics["complete"], tracking_gate_pass=metrics["tracking_gate_pass"]))
        rows.append(dict(start=start, matched_steps=common, product=results[0], weighted_sum=results[1]))
    return rows


def compare(output, arms):
    rows = equal_prefix_rows(output, arms["product"]["replay"]["windows"], arms["weighted_sum"]["replay"]["windows"])
    summary = {}
    for arm in arms:
        windows = [row[arm] for row in rows]
        evaluation = arms[arm]["replay"]["full_reference"]["ppo"]
        summary[arm] = dict(
            mean_matched_position_rmse_mm=mean(row["position_rmse_mm"] for row in windows),
            mean_matched_rotation_rmse_deg=mean(row["rotation_rmse_deg"] for row in windows),
            precision_pass=sum(row["tracking_gate_pass"] for row in windows),
            windows_completed=sum(row["complete"] for row in windows),
            window_count=len(windows), full_observed_seconds=evaluation["actual_duration_s"],
            full_observed_steps=evaluation["observed_control_intervals"],
            full_failure=evaluation["failure"],
        )
    return dict(status="EXECUTED", evaluation_gravity_g=1., horizon=HORIZON, thresholds=TARGETS,
                aggregation="Each window is equally weighted after measuring both arms on its common observed prefix.",
                arms=summary, windows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--qualification", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    asset = load_object_asset("cube1")
    reference, audit = load_cube1_reference(args.library, asset.load_model())
    starts = shared_starts(args.qualification, reference)
    write(output / "reference_audit.json", audit)
    write(output / "protocol.json", dict(
        clip=reference.recording, reference_sha256=reference.sha256, seed=SEED, worlds=SMALL_WORLDS,
        updates_per_arm=UPDATES, rollout=ROLLOUT, transitions_per_arm=SMALL_WORLDS * ROLLOUT * UPDATES,
        horizon=HORIZON, training_gravity_g=list(GRAVITY_RAMP.values()) + [1.] * (UPDATES - len(GRAVITY_RAMP)),
        fresh_models=True, same_architecture_and_hyperparameters=True, continued_after_update=SMALL_UPDATES,
        comparison_terms=list(CHANNELS), weighted_sum=list(ADDITIVE_WEIGHTS), evaluation_gravity_g=1.,
        strict_gate=TARGETS, sample_scope="fixed-budget pilot",
    ))
    arms = {}
    for label, weights in (("product", None), ("weighted_sum", ADDITIVE_WEIGHTS)):
        metrics, replay = run_arm(asset, reference, starts, output / label, RewardConfig(object_term_weights=weights))
        arms[label] = dict(metrics=metrics, replay=replay)
    result = compare(output, arms)
    write(output / "comparison.json", result)
    with (output / "matched_windows.csv").open("w", newline="", encoding="utf-8") as stream:
        csv_writer = csv.writer(stream)
        csv_writer.writerow(("start_frame", "matched_steps", "variant", "position_rmse_mm", "rotation_rmse_deg",
                             "observed_steps", "complete", "tracking_gate_pass"))
        for row in result["windows"]:
            for label in arms:
                csv_writer.writerow([row["start"], row["matched_steps"], label, *row[label].values()])
    print(json.dumps(result["arms"]), flush=True)


if __name__ == "__main__":
    main()
