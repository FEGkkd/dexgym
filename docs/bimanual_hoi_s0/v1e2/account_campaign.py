"""Reconcile V1-E.2 physical, supervised, and imagined work from run receipts."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def account(run):
    historical = dict(physical_wm_controls=1_402_112, inherited_ppo_teacher_controls=1_572_864_000)
    capture = {}
    for path in sorted(run.glob("*/collection.json")) + sorted(run.glob("*/collection_report.json")):
        data = read(path)
        name = path.parent.name
        capture[name] = dict(split=data["split"], attempted=data["attempted_controls"],
                             executed=data.get("executed_controls", data.get("completed_controls")),
                             solver_substeps=data["physical_substeps"] if "physical_substeps" in data
                             else data["physical_solver_substeps"],
                             wrench_valid_controls=data.get("wrench_valid_controls"),
                             matched_probes=data.get("matched_probe_cases"),
                             seconds=data.get("seconds"))
    fit = {}
    for path in sorted(run.glob("fit*/summary.json")):
        data = read(path)
        fit[path.parent.name] = dict(variant=data["variant"], compute_role="diagnostic" if "smoke" in str(path) else "fit",
                                     optimizer_steps=data["train_wm_updates"], state_positions=data["wm_supervised_positions"],
                                     paired_draws=data["paired_sample_draws"], wall_seconds=data["seconds"],
                                     peak_cuda_bytes=data["peak_cuda_bytes"])
    reward = {}
    for path in sorted(run.glob("*/usefulness_h*/*usefulness_report.json")):
        reward[str(path.parent.relative_to(run))] = read(path)["physical_cost"]
    policies = {}
    for path in sorted(run.glob("policy*/policy_summary.json")):
        data = read(path)
        policies[path.parent.name] = {
            key: data[key] for key in ("status", "counters", "wall_seconds", "initial_critic_collection",
                                      "real_critic_initial_optimizer_steps", "subsequent_qualification_controls",
                                      "subsequent_qualification_solver_substeps")
        }
    return dict(historical=historical, measured_capture=capture, matched_reward_tests=reward,
                placed_model_updates=fit, measured_policy_attempts=policies,
                new_wm_pretraining_attempted_controls=sum(
                    row["attempted"] for name, row in capture.items() if name.startswith(("d0_", "d1_", "d2_"))
                    and row["split"] == "train"
                ),
                new_wm_pretraining_solver_substeps=sum(
                    row["solver_substeps"] for name, row in capture.items() if name.startswith(("d0_", "d1_", "d2_"))
                    and row["split"] == "train"
                ),
                fitted_wm_optimizer_steps=sum(row["optimizer_steps"] for row in fit.values()
                                              if row["compute_role"] == "fit"),
                fitted_state_positions=sum(row["state_positions"] for row in fit.values()
                                           if row["compute_role"] == "fit"),
                paired_sample_draws=sum(row["paired_draws"] for row in fit.values() if row["compute_role"] == "fit"),
                cumulative_wm_fit_gpu_job_hours=sum(row["wall_seconds"] for row in fit.values()
                                                    if row["compute_role"] == "fit") / 3600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(account(args.campaign), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
