"""Evaluate the one frozen 10000-update actor in five nominal episodes per backend."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.evaluate import write_json
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import load_v1g_actor
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.remote_online import open_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_evaluate import _attempt, _bind_actor


ITERATION = 10000
TRIALS = 5


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def linked_native_trial(run, output, latest, actor_meta):
    milestone = run / "learner" / "evaluations" / f"{ITERATION:05d}"
    completed = read(milestone / "completed.json")
    if (completed["iteration"] != ITERATION or completed["checkpoint"] != latest["checkpoint"]
            or completed["checkpoint_sha256"] != latest["sha256"]
            or completed["task_fingerprint"] != actor_meta["task_fingerprint"]):
        raise ValueError("The scheduled Native trial was run on a different policy")
    result = completed["full"].copy()
    name = result.get("trace_file")
    if name:
        source = milestone / Path(name).name
        target = output / "native_trial_01.npz"
        if digest(source) != result["trace_sha256"]:
            raise ValueError("Scheduled Native trace checksum mismatch")
        if not target.exists():
            target.hardlink_to(source)
        if digest(target) != result["trace_sha256"]:
            raise ValueError("Native trace copy checksum mismatch")
        result["trace_file"] = target.name
    return dict(trial=1, source="scheduled_iteration_10000_native_evaluation", **result)


def evaluate(run):
    learner = run / "learner"
    latest = read(learner / "latest_checkpoint.json")
    if latest["iteration"] != ITERATION or latest["checkpoint"] != f"checkpoint_{ITERATION:05d}.pt":
        raise ValueError("Expected the saved iteration-10000 evaluation checkpoint")
    actor_path = learner / latest["actor"]["file"]
    actor_sha = digest(actor_path)
    if actor_sha != latest["actor"]["sha256"]:
        raise ValueError("Actor-only checkpoint checksum mismatch")
    actor, actor_meta = load_v1g_actor(actor_path)
    if actor_meta["iteration"] != ITERATION or actor_meta["training_smoke"]:
        raise ValueError("Expected the full-training iteration-10000 Actor")
    reference_file = run / "input" / "reference.npz"
    qualification = run / "input" / "rsi_qualification.json"
    asset, model, reference, starts = open_scene(reference_file, qualification)
    physical_identity, reward_config, action_config = _bind_actor(actor_meta, asset, reference, qualification)
    horizon = reference.control_intervals
    output = run / "evaluation_10000"
    output.mkdir(exist_ok=True)
    report_path = output / "nominal_evaluation.json"
    if report_path.exists():
        report = read(report_path)
        if report["actor_sha256"] != actor_sha or report["physical_identity"] != physical_identity:
            raise ValueError("Existing evaluation belongs to a different actor, reference, or scene")
    else:
        report = dict(
            status="IN_PROGRESS", iteration=ITERATION, actor_file=actor_path.name,
            actor_sha256=actor_sha, task_fingerprint=actor_meta["task_fingerprint"],
            reference_sha256=reference.sha256, physical_identity=physical_identity,
            actor_architecture=actor_meta["actor_architecture"], gravity_g=1.0,
            start_frame=0, planned_controls=horizon, planned_trials_per_backend=TRIALS,
            nominal={"native": [linked_native_trial(run, output, latest, actor_meta)], "warp": []},
        )
        write_json(report_path, report)
        print("RECORDED native 1/5 (scheduled iteration-10000 rollout)", flush=True)

    for backend, device in (("native", "cpu"), ("warp", "cuda:0")):
        rows = report["nominal"][backend]
        if [row["trial"] for row in rows] != list(range(1, len(rows) + 1)) or len(rows) > TRIALS:
            raise ValueError(f"Invalid saved sequence of {backend} trial IDs")
        for index in range(len(rows) + 1, TRIALS + 1):
            path = output / f"{backend}_trial_{index:02d}.npz"
            if path.exists():
                raise FileExistsError(f"Unregistered partial trial requires investigation: {path}")
            result = _attempt(model, reference, starts, actor, device, horizon, path,
                              reward_config=reward_config, action_config=action_config)
            rows.append(dict(trial=index, source="standalone_nominal_rollout", **result))
            write_json(report_path, report)
            print(f"RECORDED {backend} {index}/{TRIALS}: {result['observed_control_intervals']}/{horizon}", flush=True)

    report["nominal_totals"] = {
        backend: dict(attempted=len(rows), completed=sum(row["complete"] for row in rows),
                      passed=sum(row["pass"] for row in rows))
        for backend, rows in report["nominal"].items()
    }
    report["status"] = "COMPLETE"
    report["all_nominal_trials_passed"] = all(
        row["passed"] == row["attempted"] == TRIALS for row in report["nominal_totals"].values()
    )
    write_json(report_path, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.run.resolve())
