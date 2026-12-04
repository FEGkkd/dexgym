"""Report actual E.3 budgets and prepare the plot manifest from recorded runs."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    run = args.run
    qualification = read(run / "independent/qualification.json")
    selected = read(run / "final_model_selection.json")
    physical = {}
    groups = {
        "preview": ("pilot512", "pilot1024", "pilot2048"),
        "train": ("d0_train", "d1_extra", "d2_extra"),
        "heldout": ("development", "qualification", "qualification_cold"),
    }
    for group, names in groups.items():
        for name in names:
            source = read(run / name / "replay_audit.json")
            physical[name] = dict(group=group, attempted=source["attempted_controls"],
                                  completed=source["completed_controls"], valid=source["valid_transitions"],
                                  substeps=source["solver_substeps"], episodes=source["physical_episodes"],
                                  measured_seconds=source["wall_seconds"])
    for name in ("contact_development_v2", "contact_qualification"):
        source = read(run / name / "collection_report.json")
        physical[name] = dict(group="heldout_contact", attempted=source["attempted_controls"],
                              completed=source["completed_controls"], substeps=source["physical_solver_substeps"],
                              matched_snapshot_branches=source["matched_probe_cases"], measured_seconds=source["seconds"])
    supplemental = run / "contact_all_axes/collection_report.json"
    if supplemental.is_file():
        source = read(supplemental)
        physical["contact_all_axes"] = dict(group="supplemental_contact", attempted=source["attempted_controls"],
                                            completed=source["completed_controls"], substeps=source["physical_solver_substeps"],
                                            matched_snapshot_branches=source["matched_probe_cases"],
                                            measured_seconds=source["seconds"])
    if native := qualification.get("native"):
        physical["native"] = dict(group="native_qualification", attempted=native["attempted_controls"],
                                  substeps=native["total_measured_solver_steps"])
    if reward := qualification.get("r0_diagnostic"):
        cost = reward["physical_cost"]
        physical["r0"] = dict(group="warp_reward_diagnostic", attempted=cost["attempted_control_intervals"],
                              completed=cost["completed_control_intervals"], substeps=cost["solver_substeps"])

    rows = {}
    for config in run.glob("*/config.json"):
        folder = config.parent
        if not (folder / "train.jsonl").exists() or not (folder / "summary.json").exists():
            continue
        profile = read(folder / "summary.json")
        model = read(config)
        previous = model["args"]["resume"]
        old = read(Path(previous).with_suffix(".json"))["summary"]["supervised_positions"] if previous else 0
        logged = [json.loads(line) for line in (folder / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        peaks = [event["peak_allocated_gpu_mib"] for event in logged
                 if event["phase"] == "train" and event["peak_allocated_gpu_mib"] is not None]
        rows[folder.name] = dict(code_commit=model["code_commit"], variant=model["model"]["variant"],
                                 optimizer_updates=profile["updates_this_run"], endpoint=profile["final_update"],
                                 supervised_positions=profile["cumulative_supervised_positions"] - old,
                                 fit_seconds=profile["training_seconds"], evaluation_seconds=profile["evaluation_seconds"],
                                 run_wall_seconds=profile["wall_seconds"], max_torch_allocated_mib=max(peaks, default=None),
                                 best_checkpoint_sha256=profile["best_sha256"])
    fit_s = sum(row["fit_seconds"] for row in rows.values())
    collection_s = sum(row.get("measured_seconds", 0.) for row in physical.values())
    write(run / "experiment_accounting.json", {
        "physical": physical, "training": rows, "new_attempted_controls": sum(r["attempted"] for r in physical.values()),
        "new_solver_substeps": sum(r["substeps"] for r in physical.values()),
        "new_valid_training_controls": sum(r["valid"] for r in physical.values() if r["group"] == "train"),
        "historical_wm_physical_sampling_controls": 1_698_560, "historical_ppo6000_controls": 1_572_864_000,
        "optimizer_updates_disjoint_runs": sum(r["optimizer_updates"] for r in rows.values()),
        "supervised_positions_disjoint_runs": sum(r["supervised_positions"] for r in rows.values()),
        "measured_wm_fit_seconds": fit_s, "measured_warp_acquisition_seconds": collection_s,
        "measured_gpu_hours_fit_plus_acquisition": (fit_s + collection_s) / 3600,
        "qualified_evaluation_wall_seconds": qualification.get("wall_seconds"),
        "gpu_hours_scope": "Model optimizer wall time and measured Warp acquisitions on one RTX 5090. "
                           "Separate Native, qualification model/gradient scoring and packaging elapsed are not included.",
        "actor_updates": 0, "critic_updates": 0, "policy_training_transitions": 0,
        "selected_update": selected["candidates"][selected["selected"]]["update"],
    })

    size = read(run / "long_registration.json")["selected_data"]
    line = ["matched_d0", f"scale_{size}_10k", "long_main"]
    curve = run / "long_lineage_train.jsonl"
    with curve.open("w", encoding="utf-8") as stream:
        for role in line:
            for row in (run / role / "train.jsonl").read_text(encoding="utf-8").splitlines():
                stream.write(row + "\n")
    metrics = ("object_position_mm", "object_rotation_deg", "keypoint_mm")
    scaling = []
    count = 0
    for tag, data in (("1m", "d0_train"), ("3m", "d1_extra"), ("5m", "d2_extra")):
        count += physical[data]["valid"]
        stats = read(run / f"scale_{tag}_10k/wm_10000.json")["summary"]["development"]["4"]["all"]
        scaling.append(dict(new_distinct_valid_training_controls=count, wm_optimizer_updates=10000,
                            h4_p95={key: stats[key]["p95"] for key in metrics}))
    report = "independent/qualification.json"
    figure_models = [
        {"label": label, "qualification_model": name, "training_log": f"matched_{name}/train.jsonl",
         "prediction_report": report} for label, name in (("Baseline", "baseline"), ("WM-D0", "d0"), ("WM-D1", "d1"))
    ]
    long_name = "long40" if "long40" in qualification["models"] else "locked"
    figure_models.append({
        "label": "WM-D0 40k", "qualification_model": long_name,
        "training_log": curve.name, "prediction_report": report, "scaling": scaling,
    })
    if long_name != "locked":
        winner = selected["selected"]
        limit = selected["candidates"][winner]["update"]
        source = ["matched_d0", "scale_5m_10k"] if winner == "scale5" else line
        locked_log = run / "locked_lineage_train.jsonl"
        with locked_log.open("w", encoding="utf-8") as stream:
            for role in source:
                for row in (run / role / "train.jsonl").read_text(encoding="utf-8").splitlines():
                    event = json.loads(row)
                    if event["phase"] in ("train", "development") and event["update"] <= limit:
                        stream.write(row + "\n")
        figure_models.append(dict(label=f"Locked WM {limit} updates", qualification_model="locked",
                                  training_log=locked_log.name, prediction_report=report))
    write(run / "figure_inputs.json", {"models": figure_models})


if __name__ == "__main__":
    main()
