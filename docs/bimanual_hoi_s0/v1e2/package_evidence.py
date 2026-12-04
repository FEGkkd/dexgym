"""Package measured V1-E.2 releases and record the SHA-256 of each payload."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import tarfile


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def copy(source, destination):
    if source.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def archive(output, sources):
    sources = [(path, name) for path, name in sources if path.is_file()]
    if not sources:
        return None
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:xz", preset=3) as stream:
        for path, name in sources:
            stream.add(path, arcname=name, recursive=False)
    if output.stat().st_size > 92 * 1024**2:
        raise ValueError(f"{output.name} exceeds the evidence file size budget")
    return dict(archive_sha256=digest(output), entries=[
        dict(path=name, uncompressed_bytes=path.stat().st_size, sha256=digest(path)) for path, name in sources
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("repository", type=Path)
    parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--figure-dir", type=Path)
    args = parser.parse_args()
    run, repo = args.campaign, args.repository
    evidence = repo / "docs/bimanual_hoi_s0/v1e2/evidence"
    models = repo / "models/bimanual_hoi_s0/v1e2"
    evidence.mkdir(parents=True, exist_ok=True)
    packaged = {}

    for name in ("split.json", "readiness_protocol.json", "selection_1000.json", "selection_final.json",
                 "runtime.json", "final_accounting.json", "regression_final.log"):
        copy(run / name, evidence / name)

    for folder in sorted(run.glob("oracle_*")):
        if not folder.is_dir() or not (folder / "oracle.json").exists():
            continue
        target = evidence / "oracle" / folder.name
        for name in ("oracle.json", "campaign_manifest.json", "rollout_split.json", "independent_review.json"):
            copy(folder / name, target / name)
        raw = [(folder / name, name) for name in ("substep_oracle.pt", "selected_raw_contacts.pt")]
        packaged[folder.name] = archive(target / "raw.tar.xz", raw)

    for folder in sorted(run.iterdir()):
        if not folder.is_dir():
            continue
        name = folder.name
        if name.startswith(("d0_", "d1_", "d2_", "pilot_qualification_pairs", "final_qualification_pairs")):
            target = evidence / "collection" / name
            for metrics in ("campaign_manifest.json", "collection.json", "collection_report.json", "registration.json",
                            "rollout_split.json", "directions.json"):
                copy(folder / metrics, target / metrics)
            branch = sorted(folder.glob("branches-*.pt"))
            representative = branch[::max(1, len(branch) // 12)][:12]
            sources = []
            for path in representative:
                sources.extend(((path, path.name), (path.with_suffix(".json"), path.with_suffix(".json").name)))
            if sources:
                packaged[name] = archive(target / "representative_matched_branches.tar.xz", sources)
        if name.startswith("fit") and name != "fit_smoke_c0" and (folder / "summary.json").exists():
            target = evidence / "fitting" / name
            for path in (folder / "campaign_manifest.json", folder / "events.jsonl", folder / "summary.json",
                         folder / "initial_development.json", *sorted(folder.glob("development_*.json"))):
                copy(path, target / path.name)
        if (folder / "readiness.json").exists() and (folder / "short_prediction.json").exists():
            target = evidence / "qualification" / name
            for path in folder.glob("*.json"):
                copy(path, target / path.name)
            sources = [(path, path.name) for path in folder.glob("*_tensors.pt")]
            for horizon in sorted(folder.glob("usefulness_h*")):
                for path in horizon.iterdir():
                    if path.suffix == ".json":
                        copy(path, target / horizon.name / path.name)
                    if path.is_file() and path.suffix == ".pt":
                        sources.append((path, str(path.relative_to(folder))))
            if sources:
                packaged[name] = archive(target / "raw_qualification.tar.xz", sources)
        if (folder / "policy_summary.json").exists():
            target = evidence / "policy" / name
            for path in folder.glob("*.json"):
                copy(path, target / path.name)
            for native in folder.glob("native_*"):
                if native.is_dir():
                    for path in native.glob("*.json"):
                        copy(path, target / native.name / path.name)
                    copy(native / "native_full_actor.npz", target / native.name / "native_full_actor.npz")
        if name.startswith(("native_bounded", "benchmark_")):
            target = evidence / name
            for path in folder.iterdir():
                if path.is_file() and path.suffix in (".json", ".npz"):
                    copy(path, target / path.name)

    for path in args.checkpoint:
        target = models / path.parent.name
        for payload in (path, path.with_suffix(".json"), path.with_name(path.stem + "_sampling.pt")):
            if not payload.exists():
                raise FileNotFoundError(payload)
            if payload.stat().st_size > 92 * 1024**2:
                raise ValueError(f"Publish {payload.name} using a verified large-file channel")
            copy(payload, target / payload.name)
    if args.figure_dir:
        for path in args.figure_dir.glob("*.png"):
            copy(path, evidence / "figures" / path.name)

    files = {}
    for parent in (evidence, models):
        for path in sorted(parent.rglob("*")):
            if path.is_file() and path.name != "artifact_index.json":
                files[str(path.relative_to(repo))] = dict(bytes=path.stat().st_size, sha256=digest(path))
    (evidence / "artifact_index.json").write_text(json.dumps(
        dict(files=files, archived_raw_evidence=packaged,
             bulky_replay="Reproduce from capture manifests, input hashes and the published commands"),
        indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
