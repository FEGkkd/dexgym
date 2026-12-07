"""Account for both retained and discarded train interactions."""
import argparse
import json
from pathlib import Path


def records(path):
    if path.exists():
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                yield json.loads(line)


def summarize(rows, manifest):
    rows=list(rows)
    pi_updates=sum(bool(row["policy"]) for row in rows)
    cfg=manifest["identity"]["learner"]
    return dict(
        logged_updates=len(rows),
        attempted_physical_transitions=len(rows)*manifest["config"]["num_envs"]*round(1/cfg["utd"]),
        valid_physical_transitions=sum(row["physical"]["physical_valid_transitions"] for row in rows),
        physical_solver_substeps=sum(row["physical"]["physical_solver_substeps"] for row in rows),
        world_model_updates=len(rows)*cfg["wm_batches"],
        actor_updates=pi_updates,
        critic_updates=pi_updates*cfg["critic_epochs"]*cfg["critic_minibatches"],
        active_iteration_seconds=sum(row["iteration_seconds"] for row in rows),
        first_iteration=min((row["iteration"] for row in rows),default=None),
        last_iteration=max((row["iteration"] for row in rows),default=None),
    )


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    manifest=json.loads((args.run/"manifest.json").read_text())
    prefill=json.loads((args.run/"prefill.json").read_text())
    counts=dict(retained=summarize(records(args.run/"training_metrics.jsonl"),manifest),
                discarded=summarize(records(args.run/"reworked_metrics.jsonl"),manifest),
                prefill=dict(physical_transitions=prefill["collected_transitions"],
                             solver_substeps=prefill["actual_solver_substeps"]),
                checkpoint_and_evaluation_cost_included=False)
    args.output.write_text(json.dumps(counts,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
