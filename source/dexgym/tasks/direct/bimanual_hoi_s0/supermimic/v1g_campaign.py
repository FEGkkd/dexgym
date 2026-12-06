"""The fixed-physics V1-G 60,000-update campaign and its physical reviews."""

from dataclasses import asdict
import json
import re

import torch

from .online_observation import load_v1g_actor, v1g_actor_metadata
from .online_training import get_rng, hash_file, pointers, restore_rng, write_json
from .v1g_contract import ACTION_SCALES, CAMPAIGN_REWARDS
from .v1g_evaluate import FULL_HORIZON, _attempt, _bind_actor

DEVICES = {"native": "cpu", "warp": "cuda:0"}
CHECKPOINT = re.compile(r"(checkpoint|recovery)_[0-9]{5}([.]pt|[.]replay[.]pt[.]zst|[.]actor[.]pt)$")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reward_name(config):
    for name, option in CAMPAIGN_REWARDS.items():
        if config == asdict(option):
            return name
    raise ValueError("Unknown campaign reward")


def object_metric(trial, name, statistic, fallback=10000.):
    row = trial.get("observed_time_metrics", {}).get("object", {}).get(name, {})
    if isinstance(row, dict):
        return row.get(statistic) if isinstance(row.get(statistic), (int, float)) else fallback
    return row if isinstance(row, (int, float)) else fallback


def peak(trial):
    value = trial.get("graded_penetration", {}).get("peak_by_contact_class_mm", {}).get("hand_object")
    return value if isinstance(value, (int, float)) else 10000.


def rank(rows):
    clean = sum(not trial["numerical_failure"] and not (trial.get("failure") or {}).get("overflow")
                and not trial["mid_episode_resets"] and trial["observed_control_intervals"] > 0 for trial in rows)
    return [clean, sum(trial["pass"] for trial in rows),
            min(trial["observed_control_intervals"] for trial in rows), sum(trial["complete"] for trial in rows),
            int(all(trial["graded_penetration"]["pass"] for trial in rows)),
            -max(object_metric(trial, "position_mm", "rms") / 15.
                 + object_metric(trial, "rotation_deg", "rms") / 15. for trial in rows),
            -max(peak(trial) for trial in rows)]


def decide(current, rows, score, history):
    if score[0] < 2:
        return current, "Hold while the physical evaluation has an invalid backend"
    if current != "R0":
        entry = next((row for row in reversed(history) if row["reward"] == "R0"
                      and row["next_reward"] == current), None)
        if entry is not None:
            previous = entry["score"]
            lost_survival = score[1] < previous[1] or score[2] < previous[2]
            gained = score[1] > previous[1] or score[2] > previous[2]
            improved_tracking = score[5] > previous[5] + .1 and score[2] == previous[2]
            improved_depth = current == "penetration" and score[6] > previous[6] + .6
            if lost_survival or not (gained or improved_tracking or improved_depth):
                return "R0", "Return to the baseline reward after the single-factor trial failed to improve physical tracking"
        return current, "Keep the current reward while physical performance improves or is being confirmed"

    used = {row["next_reward"] for row in history}
    worst_position = max(object_metric(trial, "position_mm", "rms") for trial in rows)
    worst_rotation = max(object_metric(trial, "rotation_deg", "rms") for trial in rows)
    extra_rotation = max(object_metric(trial, "cumulative_rotation_deg", "rms", 0.)
                         / max(object_metric(trial, "target_cumulative_rotation_deg", "rms", 1.), 1.)
                         for trial in rows)
    priorities = []
    if max(peak(trial) for trial in rows) > 5.:
        priorities.append(("penetration", "Peak hand-object penetration crossed the immediate termination band"))
    if score[2] < 150:
        priorities.extend([
            ("relative_position", "Early loss of support makes hand-object relative geometry the first tracking target"),
            ("wrist_position", "Early failure persists, so test more precise wrist position tracking"),
        ])
    if score[2] >= 50 and extra_rotation > 1.2:
        priorities.append(("angular_velocity", "The physical object accumulates extra rotation against the target"))
    if worst_rotation > 15.:
        priorities.append(("rotation", "Observed object orientation error exceeds the trajectory acceptance scale"))
    if worst_position > 15.:
        priorities.append(("position", "Observed object position error exceeds the trajectory acceptance scale"))
    action_rates = [trial.get("measured_smoothness", {}).get("bounded_actor_action_rate_per_s", {}).get("p95", 0.)
                    for trial in rows]
    if score[2] >= 150 and max(value or 0. for value in action_rates) > 30.:
        priorities.append(("action_smoothness", "The control trace crosses the predeclared action-rate diagnostic threshold"))
    return next(((name, reason) for name, reason in priorities if name not in used),
                (current, "Continue the baseline with the existing comparisons and remaining optimization budget"))


class Campaign:
    def __init__(self, output):
        self.output = output
        self.best_path = output / "best_checkpoint.json"

    def checkpoint_reward(self):
        pointer = read(pointers(self.output))
        payload = torch.load(self.output / pointer["checkpoint"], map_location="cpu", mmap=True, weights_only=True)
        return CAMPAIGN_REWARDS[reward_name(payload["reward_config"])]

    def _actor(self, pointer, args, asset, reference):
        path = self.output / pointer["actor"]["file"]
        if hash_file(path) != pointer["actor"]["sha256"]:
            raise ValueError("Campaign actor digest mismatch")
        actor, metadata = load_v1g_actor(path)
        if metadata["iteration"] != pointer["iteration"] or metadata["training_smoke"]:
            raise ValueError("Expected the exact campaign Actor export")
        physical, reward, action = _bind_actor(metadata, asset, reference, args)
        if action != ACTION_SCALES:
            raise ValueError("The campaign requires the current 25 mm and 15 degree action contract")
        return actor, metadata, physical, reward, action

    def milestone(self, model, identity, watchdog, args, engine, asset, reference, starts, checkpoint, row):
        pointer = read(pointers(self.output))
        folder = self.output / "evaluations" / f"{engine.iteration:05d}"
        folder.mkdir(parents=True, exist_ok=True)
        receipt_path = folder / "completed.json"
        stage_reward = reward_name(asdict(engine.task.reward_config))
        if receipt_path.exists():
            receipt = read(receipt_path)
            if receipt["checkpoint_sha256"] != pointer["sha256"] or receipt["reward"] != stage_reward:
                raise ValueError("Campaign review refers to different checkpoint contents")
        else:
            actor, metadata, physical, reward, action = self._actor(pointer, args.qualification, asset, reference)
            rng = get_rng()
            try:
                trials = {name: _attempt(model, reference, starts, actor, device, FULL_HORIZON,
                                        folder / f"{name}_01.npz", action_config=action, reward_config=reward)
                          for name, device in DEVICES.items()}
            finally:
                restore_rng(rng)
            rows = list(trials.values())
            score = rank(rows)
            history = [read(path) for path in sorted((self.output / "evaluations").glob("*/completed.json"))
                       if int(path.parent.name) < engine.iteration]
            next_reward, reason = (decide(stage_reward, rows, score, history) if engine.iteration < 60000
                                   else (stage_reward, "Final training boundary"))
            incumbent = read(self.best_path) if self.best_path.exists() else None
            selected = incumbent is None or score > incumbent["score"]
            best = dict(pointer=pointer, score=score, reward=stage_reward) if selected else incumbent
            receipt = dict(iteration=engine.iteration, checkpoint=checkpoint.name, checkpoint_sha256=pointer["sha256"],
                           actor_sha256=pointer["actor"]["sha256"], task_fingerprint=metadata["task_fingerprint"],
                           physical_identity=physical, reward=stage_reward, reward_config=asdict(reward), trials=trials,
                           score=score, next_reward=next_reward, reason=reason, best=best)
            write_json(folder / "training_metrics.json", row)
            write_json(receipt_path, receipt)
        write_json(self.best_path, receipt["best"])
        target = CAMPAIGN_REWARDS[receipt["next_reward"]]
        if target != engine.task.reward_config:
            engine.task.set_reward_config(target)
            identity["reward"] = asdict(target)
            identity["task_fingerprint"] = v1g_actor_metadata(identity, 0)["task_fingerprint"]
            watchdog.clear()
        self.prune()
        print(json.dumps(dict(event="campaign_review", iteration=engine.iteration, reward=receipt["reward"],
                              score=receipt["score"], next_reward=receipt["next_reward"],
                              reason=receipt["reason"], best=receipt["best"]["pointer"]["iteration"])), flush=True)

    def prune(self):
        latest = read(pointers(self.output))
        keep = [latest]
        if self.best_path.exists():
            keep.append(read(self.best_path)["pointer"])
        names = {name for record in keep for name in
                 (record["checkpoint"], record["actor"]["file"], record["replay"]["file"])}
        if not all((self.output / name).is_file() for name in names):
            raise FileNotFoundError("Cannot prune before both retained checkpoint bundles are complete")
        for child in self.output.iterdir():
            if CHECKPOINT.fullmatch(child.name) and child.name not in names:
                child.unlink()

    def finish(self, asset, model, reference, starts):
        best = read(self.best_path)
        pointer = best["pointer"]
        args = read(self.output / "manifest.json")
        from pathlib import Path
        actor, metadata, physical, reward, action = self._actor(pointer, Path(args["qualification"]), asset, reference)
        folder = self.output / "final_1g"
        folder.mkdir(exist_ok=True)
        target = folder / "evaluation.json"
        trial_map = {"native": [], "warp": []}
        result = (read(target) if target.exists() else
                  dict(status="IN_PROGRESS", selected_iteration=pointer["iteration"], actor=pointer["actor"],
                       gravity_g=1., reference_sha256=reference.sha256, task_fingerprint=metadata["task_fingerprint"],
                       reward=best["reward"], reward_config=asdict(reward), physical_identity=physical, nominal=trial_map))
        if result["actor"] != pointer["actor"]:
            raise ValueError("Final evaluations must all use the frozen selected Actor")
        for name, device in DEVICES.items():
            rows = result["nominal"][name]
            for index in range(len(rows) + 1, 6):
                trace = folder / f"{name}_{index:02d}.npz"
                trial = _attempt(model, reference, starts, actor, device, FULL_HORIZON, trace,
                                 action_config=action, reward_config=reward)
                rows.append(dict(trial=index, **trial))
                write_json(target, result)
        result["status"] = "COMPLETE"
        result["nominal_totals"] = {name: dict(trials=len(rows), complete=sum(row["complete"] for row in rows),
                                              passed=sum(row["pass"] for row in rows))
                                    for name, rows in result["nominal"].items()}
        write_json(target, result)
        self.prune()
        print(json.dumps(dict(event="campaign_complete", selected=pointer["iteration"],
                              final=result["nominal_totals"])), flush=True)
