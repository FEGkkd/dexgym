"""Delivered 50 Hz robot references of recorded cube takes -> a clip library that the trainer opens. Copies; never edits the source.
usage: build_station_library.py TEMPLATE_LIBRARY OUT NPZ..."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

template, out = Path(sys.argv[1]), Path(sys.argv[2])
old = json.loads((template / "manifest.json").read_text())
if not (out / "assets").exists():
    shutil.copytree(template / "assets", out / "assets", symlinks=False)
clips = []
for source in map(Path, sys.argv[3:]):
    take, first, last = source.name.split("_")[:3]
    with np.load(source, allow_pickle=True) as z:
        if str(z["object_asset"]) != old["object_asset"]:
            raise ValueError(f"{source.name}: object {z['object_asset']} is not {old['object_asset']}")
        frames, stamps = len(z["q_ref"]), z["timestamps_ns"]
        data = dict(z, frame_ids=np.arange(frames))  # a cropped file keeps the frame numbers of the full one
    folder = Path("trajectories") / "station_20261222" / take / f"{first}_{last}"
    (out / folder).mkdir(parents=True, exist_ok=True)
    target = folder / "robot_reference_50hz.npz"
    if np.array_equal(np.load(source)["frame_ids"], data["frame_ids"]):
        shutil.copyfile(source, out / target)
    else:
        np.savez_compressed(out / target, **data)
    clips.append(dict(id=f"{take}/{first}_{last}", take=take, clip=f"{first}_{last}", collection="station_20261222", frames=frames,
                      duration_s=frames / old["fps"], first_time_ns=int(stamps[0]), last_time_ns=int(stamps[-1]), robot_npz=str(target),
                      robot_sha256=hashlib.sha256((out / target).read_bytes()).hexdigest(), source=str(source)))
keep = {k: v for k, v in old.items() if k in ("fps", "time_step_ns", "robot", "object_asset", "abd_limits")}
(out / "manifest.json").write_text(json.dumps(dict(keep, schema_version="station_20261222", clip_count=len(clips),
                                                   frame_count=sum(c["frames"] for c in clips), clips=clips), indent=1))
print([(c["id"], c["frames"]) for c in clips])
