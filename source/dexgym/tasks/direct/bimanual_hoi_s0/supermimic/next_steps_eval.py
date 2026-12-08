"""Nominal first-frame monitoring and decision gates for the V1-G study."""

from dataclasses import asdict
import json
from pathlib import Path
import statistics

import numpy as np

from .online_observation import load_v1g_actor
from .online_training import get_rng, hash_file, restore_rng, write_json
from .v1g_evaluate import FULL_HORIZON, _attempt
from .v1g_contract import ACTION_SCALES, REWARD_CONFIG, TERMINATION_CONFIG

NOMINAL_REPEATS = 5
REPORT_POINTS = (2000, 4000, 6000)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_floor(path, reference, asset):
    floor = read(path)
    if floor["status"] != "COMPLETE" or set(floor["baselines"]) != {"native", "warp"}:
        raise ValueError("A complete paired zero-residual floor is required")
    for backend, row in floor["backends"].items():
        if (row["reference_sha256"] != reference.sha256 or row["asset_id"] != asset.asset_id
                or row["collision_parts"] != asset.collision_geom_count or row["gravity_g"] != 1
                or not 0 < floor["baselines"][backend] <= FULL_HORIZON):
            raise ValueError(f"The {backend} floor belongs to a different scene or reference")
    if (TERMINATION_CONFIG.terminate_on_penetration or REWARD_CONFIG.penetration_persistent_penalty
            or REWARD_CONFIG.penetration_immediate_penalty or ACTION_SCALES.translation_m != .025):
        raise ValueError("The study requires monitored depth, zero depth penalties, and 25-mm wrists")
    return floor["baselines"]


def wrist_statistics(trace_path, reference, maximum):
    with np.load(trace_path, allow_pickle=False) as trace:
        requested = trace["requested_wrist_pose"].reshape(-1, 2, 7)[..., :3]
        issued = trace["issued_wrist_pose"].reshape(-1, 2, 7)[..., :3]
        goal = reference.wrist_pose_ref[trace["frame_index"][1:], :, :3]
        residual = np.linalg.norm(requested - goal, axis=-1)
        actual = np.linalg.norm(issued - goal, axis=-1)
        if not len(residual) or not np.isfinite(residual).all() or not np.isfinite(actual).all():
            raise ValueError("No finite wrist residuals available")
        return dict(requested_p95_mm=(1000 * np.percentile(residual, 95, axis=0)).tolist(),
                    issued_p95_mm=(1000 * np.percentile(actual, 95, axis=0)).tolist(),
                    requested_translation_saturation=float(np.mean(residual >= .9999 * maximum)))


def training_windows(output, points, horizon):
    selected = {point: [] for point in points}
    with (output / "training_metrics.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            for point in points:
                if point - 199 <= row["iteration"] <= point:
                    selected[point].append(row)
    records = {}
    for point, rows in selected.items():
        if not rows:
            continue
        record = {key: statistics.fmean(row["physical"][key] for row in rows)
                  for key in ("reward", "contact_left", "contact_right", "wrist_translation_saturation")}
        pairs = [(row["physical"]["reward"], row["policy"]["imagined_return"] / horizon)
                 for row in rows if "imagined_return" in row["policy"]]
        record.update(iterations=len(rows), paired_reward_rows=len(pairs),
                      signed_reward_gap=statistics.fmean(b - a for a, b in pairs) if pairs else None)
        records[str(point)] = record
    return records


def criteria(prefill, training, trials, floor):
    reward = [training[str(point)]["reward"] for point in REPORT_POINTS]
    latest = training["6000"]
    nonincreasing = reward[0] >= reward[1] >= reward[2] and reward[0] > reward[2]
    eligible = {name: len(rows) == NOMINAL_REPEATS
                and all(row["initialized"] and "evaluation_error" not in row and not row["numerical_failure"]
                        for row in rows) for name, rows in trials.items()}
    medians = {name: statistics.median(row["observed_control_intervals"] for row in rows)
               for name, rows in trials.items()}
    metrics = [row.get("wrist") for rows in trials.values() for row in rows]
    measured = bool(metrics) and all(item is not None for item in metrics)
    gates = dict(training_return=reward[-1] >= prefill["reward"] - .02 and not nonincreasing,
                 contact=min(latest[key] - prefill[key] for key in ("contact_left", "contact_right")) >= -.05,
                 median_at_least_floor=all(eligible[name] and medians[name] >= floor[name] for name in floor),
                 strict_floor_improvement=all(eligible[name] and medians[name] > floor[name] for name in floor),
                 wrist=measured and max(item["requested_p95_mm"][0] for item in metrics) < 15.
                       and max(item["requested_translation_saturation"] for item in metrics) < .05,
                 imagination_gap=latest["signed_reward_gap"] is not None
                                 and abs(latest["signed_reward_gap"]) <= .05)
    return dict(status="PASS" if all(gates.values()) else "FAIL", gates=gates, median_survival=medians)


def milestones(intervals, end):
    return sorted(set(intervals).union(range(2000, end + 1, 500)))


def retain_trusted_checkpoints(output, current, trusted):
    keep = {current.name, Path(trusted).name if trusted else current.name}
    removed = []
    for saved in output.glob("checkpoint_*.pt"):
        if not saved.stem.removeprefix("checkpoint_").isdigit() or saved.name in keep:
            continue
        for extension in (".pt", ".actor.pt", ".replay.pt.zst"):
            saved.with_suffix(extension).unlink(missing_ok=True)
        removed.append(saved.name)
    return sorted(removed)


def assessment(model, floors, args, engine, asset, reference, starts, checkpoint, row):
    step = engine.iteration
    root = args.output / "evaluations" / f"{step:05d}"
    root.mkdir(parents=True, exist_ok=True)
    receipt = root / "study.json"
    checkpoint_sha = hash_file(checkpoint)
    if receipt.exists():
        old = read(receipt)
        if old["checkpoint_sha256"] != checkpoint_sha:
            raise ValueError("A study receipt already exists for a different checkpoint")
        if not (root / "task_config.json").exists():
            write_json(root / "task_config.json", asdict(engine.task.physical.config))
        return old.get("guard_stop", False)
    actor, metadata = load_v1g_actor(checkpoint.with_suffix(".actor.pt"))
    ensemble = (engine.cfg.max_iterations <= 6000 and step % 1000 == 0
                or step in (10000, 30000) or step == engine.cfg.max_iterations)
    trial_sets = {"native": []} if not ensemble else {"native": [], "warp": []}
    for name, trials in trial_sets.items():
        for repeat in range(NOMINAL_REPEATS if ensemble else 1):
            path = root / f"study_{name}_{repeat + 1:02d}.npz"
            record = _attempt(model, reference, starts, actor, "cpu" if name == "native" else "cuda:0",
                              FULL_HORIZON, path, reward_config=engine.task.reward_config,
                              action_config=engine.task.physical.config.action)
            if record["observed_control_intervals"]:
                record["wrist"] = wrist_statistics(path, reference, engine.task.physical.config.action.translation_m)
            trials.append(record)
    native = trial_sets["native"][0]
    valid = native["initialized"] and "evaluation_error" not in native and not native["numerical_failure"]
    native_controls = native["observed_control_intervals"]
    record = dict(iteration=step, checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_sha,
                  actor_iteration=metadata["iteration"], horizon=engine.cfg.horizon, floors=floors,
                  trials=trial_sets, native_guard_pass=valid and native_controls >= floors["native"],
                  median_survival={name: statistics.median(t["observed_control_intervals"] for t in trials)
                                   for name, trials in trial_sets.items()})
    previous = [read(path) for path in sorted((args.output / "evaluations").glob("*/study.json"))
                if int(path.parent.name) < step]
    if step >= 2000:
        records = [item for item in (*previous, record) if item["iteration"] >= 2000]
        record["guard_stop"] = len(records) >= 3 and all(not item["native_guard_pass"] for item in records[-3:])
    good = [item for item in previous if item["native_guard_pass"]]
    record["rollback_checkpoint"] = good[-1]["checkpoint"] if good else None
    if step == 6000 and engine.cfg.max_iterations == 6000:
        prefill = read(args.output / "prefill.json")["physical"]
        training = training_windows(args.output, REPORT_POINTS, engine.cfg.horizon)
        record["gate"] = criteria(prefill, training, trial_sets, floors)
        write_json(args.output / "study_gate.json", dict(**record["gate"], prefill=prefill, training=training))
    write_json(root / "training_metrics.json", row)
    write_json(root / "task_config.json", asdict(engine.task.physical.config))
    write_json(receipt, record)
    if record.get("guard_stop"):
        write_json(args.output / "study_guard_stop.json", record)
    trusted = str(checkpoint) if record["native_guard_pass"] else record["rollback_checkpoint"]
    removed = retain_trusted_checkpoints(args.output, checkpoint, trusted)
    if removed:
        write_json(root / "retention.json", dict(removed=removed, latest=str(checkpoint), trusted=trusted))
    print(json.dumps(dict(event="study_evaluation", iteration=step, survival=record["median_survival"],
                          guard_stop=record.get("guard_stop", False))), flush=True)
    return record.get("guard_stop", False)


def make_assessment(model, floor_path, reference, asset):
    floors = validate_floor(floor_path, reference, asset)
    def evaluate(*args):
        rng = get_rng()
        try:
            return assessment(model, floors, *args)
        finally:
            restore_rng(rng)

    return evaluate
