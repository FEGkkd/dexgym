"""Stage measured E.3 evidence and exact checkpoint bytes for the experiment commit."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copy2
import subprocess


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    copy2(source, target)


def matched_archive(source, output, name):
    """Compress once and keep each Git object safely under typical file limits."""
    output.mkdir(parents=True, exist_ok=True)
    temp = output / (name + ".gz")
    with temp.open("wb") as file:
        subprocess.run(["gzip", "-n", "-1", "-c", str(source)], stdout=file, check=True)
    subprocess.run(["split", "-b", "48M", "-d", "-a", "3", str(temp), str(temp) + ".part"], check=True)
    parts = [{"file": path.name, "sha256": sha(path), "size_bytes": path.stat().st_size}
             for path in sorted(output.glob(temp.name + ".part[0-9][0-9][0-9]"))]
    temp.unlink()
    return {"unpacked_file": source.name, "sha256": sha(source), "size_bytes": source.stat().st_size, "parts": parts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    repo = args.repo.resolve()
    evidence = repo / "docs/bimanual_hoi_s0/v1e3/evidence/seed49"
    models = repo / "models/bimanual_hoi_s0/v1e3"
    evidence.mkdir(parents=True, exist_ok=False)
    models.mkdir(parents=True, exist_ok=True)
    if (models / "index.json").exists():
        raise ValueError("The checkpoint release has already been staged")
    copy(args.split, evidence / "data/registered_split.json")

    for name in ("d0_train", "d1_extra", "d2_extra", "development", "qualification", "qualification_cold",
                 "pilot512", "pilot1024", "pilot2048"):
        for file in ("manifest.json", "replay_audit.json"):
            copy(run / name / file, evidence / "data" / name / file)
    for name in ("coverage_d0.json", "coverage_d1.json", "coverage_d2.json"):
        copy(run / name, evidence / "data" / name)
    slots = ("contact_development_v2", "contact_qualification")
    for name in slots:
        for file in ("campaign_manifest.json", "registration.json", "collection_report.json", "directions.json"):
            copy(run / name / file, evidence / "data" / name / file)
    for pattern in ("screen_*", "matched_*", "ablation_*", "scale_*", "long_main", "fit_preflight"):
        for folder in sorted(run.glob(pattern)):
            if not folder.is_dir() or not (folder / "train.jsonl").exists():
                continue
            for file in sorted(folder.glob("*.json")) + [folder / "train.jsonl"]:
                copy(file, evidence / "training" / folder.name / file.name)
    for name in ("dev_early", "contact_dev_compare", "long_dev_eval", "independent"):
        copy(run / name / "qualification.json", evidence / "evaluation" / name / "qualification.json")
    required = ("scaling_registration.json", "long_registration.json", "final_model_selection.json", "independent_lock.json",
                "latest_qualification_tests.log", "tests_latest_cpu.log", "tests_gpu.log", "independent_review.json",
                "matched.sh", "screen.sh", "long_driver.sh", "final_driver.sh", "matched_timeline.log",
                "experiment_accounting.json", "optimizer_state_verification.json")
    for name in required:
        copy(run / name, evidence / name)

    for folder in ("figures", "visualization"):
        for file in (run / folder).iterdir():
            if file.is_file():
                copy(file, evidence / folder / file.name)
    plotting = json.loads((run / "figure_inputs.json").read_text(encoding="utf-8"))
    for row in plotting["models"]:
        relative = Path(row["training_log"])
        if relative.parent == Path("."):
            copy(run / relative, evidence / "training" / relative)
        row["training_log"] = (Path("training") / relative).as_posix()
        row["prediction_report"] = "evaluation/independent/qualification.json"
    write_json(evidence / "figure_inputs.json", plotting)
    for file in (run / "independent/usefulness").glob("*.json"):
        copy(file, evidence / "evaluation/independent/usefulness" / file.name)
    if (run / "dev_independent_review_agent.json").is_file():
        copy(run / "dev_independent_review_agent.json", evidence / "evaluation/dev_independent_review_agent.json")
    payloads = {}
    for name, source in {
        "physical_tapes": run / "independent/physical_tapes.pt",
        "locked_predictions": run / "independent/predictions/locked.pt",
        "physical_gradients": run / "independent/physical_gradients.pt",
    }.items():
        if source.stat().st_size > 48 * 2**20:
            payloads[name] = matched_archive(source, evidence / "evaluation/independent/raw", name + ".pt")
        else:
            target = evidence / "evaluation/independent/raw" / source.name
            copy(source, target)
            payloads[name] = {"file": source.name, "sha256": sha(source), "size_bytes": source.stat().st_size}
    write_json(evidence / "evaluation/independent/raw/index.json", payloads)

    lock = json.loads((run / "independent_lock.json").read_text(encoding="utf-8"))
    definition = lock["candidates"]["locked"]["checkpoint"]
    best = Path(definition["path"])
    if sha(best) != definition["sha256"]:
        raise ValueError("The final locked candidate changed")
    final = run / "long_main/wm_40000.pt"
    locked = matched_archive(best, models, "locked_resume.pt")
    locked["selection_receipt"] = "docs/bimanual_hoi_s0/v1e3/evidence/seed49/final_model_selection.json"
    checkpoint_index = {"locked": locked}
    if sha(final) != locked["sha256"]:
        checkpoint_index["optimizer_40000"] = matched_archive(final, models, "optimizer_40000.pt")
    else:
        checkpoint_index["optimizer_40000"] = "See locked; identical bytes"
    write_json(models / "index.json", checkpoint_index)
    with (evidence / "SHA256SUMS").open("w", encoding="utf-8") as receipt:
        for path in sorted(evidence.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                receipt.write(f"{sha(path)}  {path.relative_to(evidence).as_posix()}\n")


if __name__ == "__main__":
    main()
