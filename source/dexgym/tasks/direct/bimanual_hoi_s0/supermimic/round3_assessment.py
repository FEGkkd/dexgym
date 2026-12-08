"""Fixed-distribution milestones and training guard for Round 3."""

import json
from pathlib import Path
import subprocess

from .next_steps_eval import retain_trusted_checkpoints
from .online_training import hash_file, write_json


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def classify(candidate, baseline, walls, history):
    matched = 0
    crossed = []
    for actor, zero in zip(candidate["windows"], baseline["windows"], strict=True):
        start = actor["start"]
        if start != zero["start"]:
            raise ValueError("Evaluation and floor starts differ")
        matched += actor["survived"] >= zero["survived"]
        targets = [end + 30 for wall, end in walls if start < wall and end + 30 <= start + 200]
        if targets:
            crossed.append(start + actor["survived"] >= max(targets))
    actions = candidate["window_action"]
    gates = dict(
        windows=matched >= 20,
        wall_windows=bool(crossed) and sum(crossed) * 2 >= len(crossed),
        cohort=candidate["median_survival"] >= baseline["median_survival"] + 30,
        fixed_return=candidate["fixed_distribution_return"] > baseline["fixed_distribution_return"]
                     and not (history[0] >= history[1] >= history[2] and history[0] > history[2]),
        residuals=actions is not None and max(actions["p95_fraction_of_limit"].values()) <= .8
                  and max(actions["saturation_fraction"].values()) < .05,
        imagination_gap=candidate["horizon_abs_gap"] <= .05,
        penetration=candidate["window_penetration_p95_mm"] is not None and candidate["window_penetration_p95_mm"] <= 5.,
    )
    return dict(gates=gates, windows_at_least_floor=matched, walls_crossed=sum(crossed), wall_windows=len(crossed))


def recovery_rank(record):
    return (record.get("status") == "PASS", *record.get("paired_rank", (0, 0, 0.)), -record["iteration"])


def full_package(path):
    path = Path(path)
    return all(path.with_suffix(suffix).is_file() for suffix in (".pt", ".actor.pt", ".replay.pt.zst"))


def make_assessment(floor_path, reference_path, qualification_path, reference_sha256, *, long_run=False):
    floor = read(floor_path)
    if floor["protocol"] != "round3-eval-v2" or floor["reference_sha256"] != reference_sha256:
        raise ValueError("Round 3 fixed floor belongs to another protocol or reference")
    if floor["window_controls"] != 200 or set(floor["by_backend"]) != {"native", "warp"}:
        raise ValueError("Round 3 requires both paired backend floors")
    from ..assets import REMOTE_CONTROL_ASSET_ID, load_remote_control_asset

    # Floors measured before the hard-shell variant carry no asset id and belong to the 165-part scene.
    if floor.get("asset_id", REMOTE_CONTROL_ASSET_ID) != load_remote_control_asset().asset_id:
        raise ValueError("The zero-residual floor was measured on another Remote Controller collision model")

    def launch(args, engine, asset, reference, starts, checkpoint, row):
        """Start the milestone measurement; the returned handle is completed by ``finish``."""
        step = engine.iteration
        output = args.output / "evaluations" / f"{step:05d}"
        output.mkdir(parents=True, exist_ok=True)
        receipt = output / "round3.json"
        sha = hash_file(checkpoint)
        handle = dict(args=args, step=step, output=output, receipt=receipt, sha=sha, checkpoint=checkpoint,
                      process=None)
        if receipt.is_file():
            record = read(receipt)
            if record["checkpoint_sha256"] != sha:
                raise ValueError("Previously measured milestone identifies a different checkpoint")
            handle["record"] = record
            return handle
        cmd = ["bash", "scripts/supermimic/host.sh", "-m", "dexgym.tasks.direct.bimanual_hoi_s0.supermimic.eval_v2",
               "--actor", str(checkpoint.with_suffix(".actor.pt")), "--checkpoint", str(checkpoint),
               "--reference", str(reference_path), "--qualification", str(qualification_path), "--output", str(output)]
        log = (output / "evaluation.log").open("w", encoding="utf-8")
        handle["log"] = log
        handle["process"] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        return handle

    def done(handle):
        return handle["process"] is None or handle["process"].poll() is not None

    def finish(handle):
        """Wait for the measurement, then apply the unchanged guard and retention rules."""
        if "record" in handle:
            return handle["record"]["guard_stop"]
        process = handle["process"]
        code = process.wait()
        handle["log"].close()
        if code:
            raise subprocess.CalledProcessError(code, process.args)
        args, step, output, receipt = handle["args"], handle["step"], handle["output"], handle["receipt"]
        sha, checkpoint = handle["sha"], handle["checkpoint"]
        if hash_file(checkpoint) != sha:
            raise ValueError("The milestone checkpoint changed during its evaluation")
        report = read(output / "eval_v2.json")
        baseline = floor["by_backend"]
        if report["cohort"] != floor["cohort"]:
            raise ValueError("Perturbations differ from the zero-residual cohort")
        prior = [read(path) for path in sorted((args.output / "evaluations").glob("*/round3.json"))
                 if int(path.parent.name) < step]
        trusted = [item for item in prior if item["guard_pass"] and full_package(item["checkpoint"])]
        trial = report["by_backend"]["native"]["actor"]["nominal"][0]
        passed = not trial["numerical"] and trial["survived"] >= baseline["native"]["zero_frame_median"]
        restart_gravity = (long_run and step == 10000 and not args.study_gravity_ramp and trial["survived"] < 300)
        guard = (restart_gravity if long_run else
                 len(prior) >= 2 and not passed and all(not item["guard_pass"] for item in prior[-2:]))
        record = dict(iteration=step, checkpoint=str(checkpoint), checkpoint_sha256=sha,
                      nominal_native_survived=trial["survived"], guard_pass=passed, guard_stop=guard,
                      rollback_checkpoint=max(trusted, key=recovery_rank)["checkpoint"] if trusted else None,
                      fixed_return={name: data["actor"]["fixed_distribution_return"]
                                    for name, data in report["by_backend"].items()},
                      median_survival={name: data["actor"]["median_survival"]
                                       for name, data in report["by_backend"].items()})
        if long_run:
            from .round3_final import audit
            final = audit(output / "eval_v2.json", floor_path)
            write_json(output / "long_acceptance.json", final)
            record.update(status=final["status"], restart_gravity=restart_gravity)
            if restart_gravity:
                write_json(args.output / "round3_gravity_restart.json", record)
        elif step == 6000:
            from ..reference.feasibility_audit import REMOTE_WALLS

            history = {item["iteration"]: item["fixed_return"] for item in (*prior, record)}
            record["criteria"] = {
                name: classify(data["actor"], baseline[name], REMOTE_WALLS,
                               [history[i][name] for i in (2000, 4000, 6000)])
                for name, data in report["by_backend"].items()
            }
            record["status"] = "PASS" if all(all(data["gates"].values())
                                             for data in record["criteria"].values()) else "FAIL"
        backend_results = report["by_backend"]
        window_counts = [
            sum(candidate["survived"] >= zero["survived"] for candidate, zero in
                zip(data["actor"]["windows"], baseline[name]["windows"], strict=True))
            for name, data in backend_results.items()
        ]
        record["paired_rank"] = [
            min(window_counts),
            min(record["median_survival"][name] - baseline[name]["median_survival"] for name in baseline),
            min(record["fixed_return"][name] / baseline[name]["fixed_distribution_return"] for name in baseline),
        ]
        best = max((*trusted, record) if passed else trusted, key=recovery_rank, default=None)
        record["retained_best_checkpoint"] = best["checkpoint"] if best else None
        write_json(receipt, record)
        if guard and not long_run:
            write_json(args.output / "round3_guard_stop.json", record)
        retained = record["retained_best_checkpoint"]
        if full_package(checkpoint) and (retained is None or full_package(retained)):
            removed = retain_trusted_checkpoints(args.output, checkpoint, retained)
            if removed:
                write_json(output / "retention.json", dict(latest=str(checkpoint), trusted=str(retained), removed=removed))
        print(json.dumps(dict(event="round3_evaluation", **record)), flush=True)
        return guard

    def evaluate(args, engine, asset, reference, starts, checkpoint, row):
        return finish(launch(args, engine, asset, reference, starts, checkpoint, row))

    evaluate.launch = launch
    evaluate.done = done
    evaluate.finish = finish
    return evaluate
