"""Collect capture-chain deliveries (robot + human npz, asset folder, table_frame.json) into one clip library.

usage (via scripts/supermimic/host.sh): build_object_clip_library.py OUTPUT NAME=DELIVERY_DIR [NAME=DELIVERY_DIR ...]
Existing clips in OUTPUT are kept; a clip of the same name is rewritten.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from dexgym.tasks.direct.bimanual_hoi_s0.assets.object_assets import library_asset_digest, register_library_asset
from dexgym.tasks.direct.bimanual_hoi_s0.reference.object_clip import SCHEMA


def one(directory, pattern):
    found = sorted(directory.glob(pattern))
    if len(found) != 1:
        raise ValueError(f"Expected one {pattern} in {directory}, found {len(found)}")
    return found[0]


def add(output, name, delivery):
    robot, human = one(delivery, "*_wuji2_bimanual_reference_50hz.npz"), one(delivery, "*_human_motion_50hz.npz")
    frame = json.loads((delivery / "table_frame.json").read_text())
    asset_id = json.loads((delivery / "asset" / "asset.json").read_text())["asset_id"]
    shutil.copytree(delivery / "asset", output / "assets" / asset_id, dirs_exist_ok=True)
    folder = output / "clips" / name
    folder.mkdir(parents=True, exist_ok=True)
    entry = dict(id=name, object_asset=asset_id, table=True, source=str(delivery),
                 camera_to_world_rotation=frame["camera_to_world_rotation"])
    for kind, path in (("robot", robot), ("human", human)):
        target = folder / f"{kind}.npz"
        shutil.copyfile(path, target)
        entry[f"{kind}_npz"] = str(target.relative_to(output))
        entry[f"{kind}_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    with np.load(robot) as archive:
        entry["frames"] = len(archive["q_ref"])
    asset = register_library_asset(output / "assets" / asset_id, table=True)
    entry["asset_digest"] = library_asset_digest(asset)
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("clips", nargs="+", metavar="NAME=DELIVERY_DIR")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else dict(schema_version=SCHEMA, fps=50, clips=[])
    for item in args.clips:
        name, _, delivery = item.partition("=")
        entry = add(args.output, name, Path(delivery).resolve())
        manifest["clips"] = [clip for clip in manifest["clips"] if clip["id"] != name] + [entry]
        print(name, entry["object_asset"], entry["frames"], "frames")
    path.write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
