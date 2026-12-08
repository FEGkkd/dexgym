"""Archive an unsuccessful lineage before restoring its last qualified package."""

import argparse
from pathlib import Path

from .online_training import hash_file, write_json
from .round3_assessment import read


def prepare(output):
    output = output.resolve(strict=True)
    guard_path = output / "round3_guard_stop.json"
    guard = read(guard_path)
    source = guard.get("rollback_checkpoint")
    if source is None:
        write_json(output / "round3_rollback.json", dict(status="NO_TRUSTED_CHECKPOINT", iteration=guard["iteration"]))
        return None
    anchor = Path(source).resolve(strict=True)
    if anchor.parent != output or not anchor.name.startswith("checkpoint_"):
        raise ValueError("Recovery must stay in the original training run")
    initial = int(anchor.stem.split("_")[-1])
    if initial >= guard["iteration"]:
        raise ValueError("Recovery checkpoint must precede the rejected milestone")
    receipt = read(output / "evaluations" / f"{initial:05d}" / "round3.json")
    if not receipt["guard_pass"] or receipt["checkpoint_sha256"] != hash_file(anchor):
        raise ValueError("Recovery checkpoint does not match its qualified evaluation")
    for extension in (".actor.pt", ".replay.pt.zst"):
        if not anchor.with_suffix(extension).is_file():
            raise FileNotFoundError(anchor.with_suffix(extension))

    attempts = output / "attempts"
    previous = [read(p) for p in attempts.glob("*/repair.json")]
    if any(item["anchor"] == str(anchor) for item in previous):
        write_json(output / "round3_rollback.json", dict(status="REPEATED_FAILURE_AT_ANCHOR", anchor=str(anchor)))
        return None

    archive = attempts / f"guard_{guard['iteration']:05d}"
    archive.mkdir(parents=True, exist_ok=True)
    for item in sorted((output / "evaluations").iterdir()):
        if item.name.isdigit() and int(item.name) > initial:
            item.rename(archive / item.name)
    for item in output.glob("checkpoint_*.pt"):
        suffix = item.stem.removeprefix("checkpoint_")
        if suffix.isdigit() and int(suffix) > initial:
            for extension in (".pt", ".actor.pt", ".replay.pt.zst"):
                artifact = item.with_suffix(extension)
                if artifact.exists():
                    artifact.rename(archive / artifact.name)
    result = dict(status="READY", anchor=str(anchor), initial=initial, frozen_until=min(6000, initial + 500),
                  anchor_sha256=receipt["checkpoint_sha256"], archived=str(archive))
    write_json(archive / "repair.json", result)
    write_json(output / "round3_rollback.json", result)
    guard_path.rename(archive / guard_path.name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output)


if __name__ == "__main__":
    main()
