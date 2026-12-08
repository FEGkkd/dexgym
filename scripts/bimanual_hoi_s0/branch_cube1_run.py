"""Start a new Cube1 run folder from one milestone of an existing run (hard links, no copies of large files)."""

import json
import os
import shutil
import sys
from pathlib import Path

import torch

source, iteration, target = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
target.mkdir(parents=True)
stem = f"checkpoint_{iteration:05d}"
for suffix in (".pt", ".actor.pt", ".replay.pt.zst"):
    os.link(source / f"{stem}{suffix}", target / f"{stem}{suffix}")
payload = torch.load(source / f"{stem}.pt", map_location="cpu", weights_only=True, mmap=True)
manifest = json.loads((source / "manifest.json").read_text())
manifest["identity"] = payload["identity"]
manifest.pop("reward_revision", None)
manifest["branched_from"] = dict(run=str(source.resolve()), iteration=iteration)
(target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
for name in ("prefill.json", "warmup_probe.json"):
    if (source / name).exists():
        shutil.copy2(source / name, target / name)
rows = [line for line in (source / "training_metrics.jsonl").read_text().splitlines()
        if json.loads(line)["iteration"] <= iteration]
(target / "training_metrics.jsonl").write_text("\n".join(rows) + "\n")
for folder in sorted((source / "evaluations").iterdir()):
    if int(folder.name) <= iteration:
        shutil.copytree(folder, target / "evaluations" / folder.name)
pointer = json.loads((source / "latest_checkpoint.json").read_text())
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_training import hash_file
pointer.update(iteration=iteration, checkpoint=f"{stem}.pt", sha256=hash_file(target / f"{stem}.pt"), milestone=True,
               replay=dict(file=f"{stem}.replay.pt.zst", sha256=payload["replay"]["sha256"],
                           bytes=(target / f"{stem}.replay.pt.zst").stat().st_size),
               actor=dict(file=f"{stem}.actor.pt", sha256=hash_file(target / f"{stem}.actor.pt")))
(target / "latest_checkpoint.json").write_text(json.dumps(pointer, indent=2) + "\n")
print("branched", target, "at", iteration, "rows", len(rows))
