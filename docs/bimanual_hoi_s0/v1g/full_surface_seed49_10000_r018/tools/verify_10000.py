
from hashlib import file_digest
import json
from math import sqrt
from pathlib import Path
import statistics
import sys

run = Path(sys.argv[1])
learner = run / "learner"
prior_run = Path((run / "parent_run.txt").read_text().strip())

def load(path):
    return json.loads(path.read_text())

def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()

def changes(old, new):
    if isinstance(old, dict) and isinstance(new, dict) and old.keys() == new.keys():
        return {f"{k}.{field}" if field else k: value
                for k in old for field, value in changes(old[k], new[k]).items()}
    return {} if old == new else {"": [old, new]}

def group_rollouts(directory, expected_iteration, expected_actor):
    result = load(directory / "nominal_evaluation.json")
    assert result["status"] == "COMPLETE"
    assert result["iteration"] == expected_iteration and result["actor_sha256"] == expected_actor
    assert result["reference_sha256"] == source_identity["physical"]["reference_sha256"]
    assert result["planned_controls"] == 1232 and result["gravity_g"] == 1.
    summaries = {}
    for backend in ("native", "warp"):
        rows = result["nominal"][backend]
        assert len(rows) == 5 and all(row["start_frame"] == row["mid_episode_resets"] == 0 for row in rows)
        assert all(row["trial"] == index for index, row in enumerate(rows, 1))
        assert all(row["trace_sha256"] == digest(directory / row["trace_file"]) for row in rows)
        durations = [row["actual_duration_s"] for row in rows]
        controls = [row["observed_control_intervals"] for row in rows]

        def pooled_rmse(key):
            values = [row["observed_time_metrics"]["object"][key] for row in rows]
            total = sum(value["finite_samples"] for value in values)
            return sqrt(sum(value["finite_samples"] * value["rms"]**2 for value in values if value["finite_samples"]) / total) if total else None

        summaries[backend] = dict(
            trials=len(rows), controls_by_trial=controls, seconds_by_trial=durations,
            completed=sum(row["complete"] for row in rows),
            passed=sum(row["pass"] for row in rows), drops=sum(row["unexpected_drops"] for row in rows),
            numerical_failures=sum(row["numerical_failure"] for row in rows),
            solver_overflows=sum(bool((row.get("failure") or {}).get("overflow")) for row in rows),
            hand_object_peak_mm=max(row["graded_penetration"]["peak_by_contact_class_mm"]["hand_object"] for row in rows),
            observed_only_position_rmse_mm=pooled_rmse("position_mm"),
            observed_only_rotation_rmse_deg=pooled_rmse("rotation_deg"),
        )
    return summaries

source_identity = load(learner / "reward_revision_source_manifest.json")["identity"]
active = load(learner / "manifest.json")
active_identity = active["identity"]
modified = changes(source_identity, active_identity)
assert set(modified) == {"learner.max_iterations", "reward.wrist_residual_weight", "task_fingerprint"}, modified
assert modified["learner.max_iterations"] == [6000, 10000]
assert modified["reward.wrist_residual_weight"] == [.012, .018]
assert active_identity["physical"]["num_envs"] == 4096
assert active_identity["learner"]["horizon"] == 16
assert active_identity["physical"]["training_gravity"] == 1.
pointer = load(learner / "latest_checkpoint.json")
source_pointer = load(prior_run / "learner" / "latest_checkpoint.json")
revision = load(learner / "wrist_reward_revision.json")
assert revision["source_checkpoint_sha256"] == source_pointer["sha256"]
assert revision["source_replay_sha256"] == source_pointer["replay"]["sha256"]
assert pointer["iteration"] == 10000 and pointer["milestone"]
for rec in (dict(file=pointer["checkpoint"], sha256=pointer["sha256"]), pointer["replay"], pointer["actor"]):
    path = learner / rec["file"]
    assert digest(path) == rec["sha256"], f"Archive digest mismatch: {path.name}"
assert digest(run / "input" / "reference.npz") == source_identity["physical"]["reference_sha256"]
with (learner / "training_metrics.jsonl").open() as file, (prior_run / "learner" / "training_metrics.jsonl").open() as prev:
    baseline = None
    for number, line in enumerate(prev, 1):
        assert line == next(file), f"The history changed at line {number}"
        baseline = json.loads(line)
    assert baseline["iteration"] == 6000
    rows = [json.loads(line) for line in file]
assert [r["iteration"] for r in rows] == list(range(6001, 10001))
last = rows[-1]
seconds = [r["iteration_seconds"] for r in rows]
diff = lambda key: last["counts"][key] - baseline["counts"][key]
optimizer_keys = ("world_model_updates", "actor_updates", "critic_updates")
updates = {key: last[key] - baseline[key] for key in optimizer_keys}
assert updates["world_model_updates"] == 20000
assert diff("attempted_physical_intervals") == 32768000
assert diff("valid_physical_intervals") == sum(r["physical"]["physical_valid_transitions"] for r in rows)
assert diff("physical_solver_substeps") == sum(r["physical"]["physical_solver_substeps"] for r in rows)
old = group_rollouts(prior_run / "evaluation_06000", 6000, source_pointer["actor"]["sha256"])
new = group_rollouts(run / "evaluation_10000", 10000, pointer["actor"]["sha256"])
summary = dict(
    iteration=10000, added_iterations=len(rows), source_iteration=6000, configuration_changes=modified,
    revision=revision, runtime=active["runtime"], checkpoint=pointer,
    environment_count=active_identity["physical"]["num_envs"],
    gravity_g=active_identity["physical"]["training_gravity"], exploration=active_identity["collection_exploration"],
    reference_sha256=active_identity["physical"]["reference_sha256"], artifact_directory=str(run),
    source_artifact_directory=str(prior_run), optimizer_updates=updates,
    counts={key: diff(key) for key in last["counts"]},
    interrupted_actor_updates=sum(r["actor_paused_for_model_repair"] for r in rows),
    physical_events={key: sum(r["physical"][key] for r in rows)
                     for key in ("numerical_failure", "solver_overflow", "partial_interval")},
    timing_s=dict(iteration_mean=statistics.mean(seconds), iteration_p50=statistics.median(seconds),
                  iteration_p95=statistics.quantiles(seconds, n=100, method="inclusive")[94],
                  continuation_wall=last["wall_seconds"] - baseline["wall_seconds"]),
    nominal_physical_evaluation_1g={"6000": old, "10000": new},
)
path = run / "continuation_summary.json"
path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print("VG_VERIFIED", summary["iteration"])
print("VG_UPDATES", *(updates[key] for key in optimizer_keys))
print("VG_TRANSITIONS", diff("attempted_physical_intervals"), diff("valid_physical_intervals"))
print("VG_WALL", round(summary["timing_s"]["continuation_wall"]), round(summary["timing_s"]["iteration_mean"], 3))
for key in ("native", "warp"):
    for n, side in ((6000, old[key]), (10000, new[key])):
        print("VG_EVAL", key, n, *side["controls_by_trial"], side["passed"], side["drops"])
        print("VG_DEPTH", key, n, round(side["hand_object_peak_mm"], 3))
