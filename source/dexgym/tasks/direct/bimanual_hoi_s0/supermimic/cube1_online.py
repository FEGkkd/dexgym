"""Open one Cube1 v3-library clip (or a window of it) for the V1-G online trainer.

The design, learner and reward are the V1-G ones; only the object, reference and RSI starts change.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..assets import load_object_asset
from ..reference.cube1 import load_cube1_reference
from ..reference.object_clip import clip_asset, is_object_library, load_object_reference
from ..reference.rsi import qualify_rsi


DEFAULT_LIBRARY = Path("/home/ubuntu/hoi_ws/hoi_mocap/outputs/reference_trajectory_library_v3_20261209")
# The 2026-12-09 rebuild replaced the 2026-12-08 folder; the pinned clips are byte-identical (SHA-256 checked).
DEFAULT_CLIP = "3456ebf3/002030_002401"


def open_reference(library, clip, window=None):
    """(asset, model, reference, audit) of a pinned cube clip or of any clip in an object clip library."""
    if is_object_library(library):
        asset = clip_asset(library, clip)
        model = asset.load_model()
        return asset, model, *load_object_reference(library, model, clip, window)
    asset = load_object_asset("cube1")
    model = asset.load_model()
    return asset, model, *load_cube1_reference(library, model, clip, window)


def open_cube1_scene(library, clip, window, qualification_path):
    asset, model, reference, _ = open_reference(library, clip, window)
    archive = json.loads(Path(qualification_path).read_text())
    sets = []
    for backend in ("native", "warp"):
        report = archive[backend]
        if (report["status"] != "PASS" or report["reference_sha256"] != reference.sha256
                or report["total_frames"] != reference.num_states):
            raise ValueError(f"The {backend} RSI qualification belongs to another Cube1 reference")
        sets.append({row["index"] for row in report["rows"] if row["eligible"]})
    starts = np.asarray(sorted(sets[0] & sets[1]), dtype=np.int64)
    if 0 not in starts:
        raise ValueError("The qualification must include frame zero of the selected Cube1 reference")
    return asset, model, reference, starts


def prepare(args):
    """Write the reference audit and the paired Native/Warp RSI qualification once."""
    from ..physics.native import NativePhysics
    from ..physics.warp import WarpPhysics

    args.output.mkdir(parents=True, exist_ok=True)
    asset, _, reference, audit = open_reference(args.library, args.clip, args.window)
    (args.output / "reference_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    reports = {}
    for name, backend in (("native", NativePhysics), ("warp", WarpPhysics)):
        result = qualify_rsi(reference, backend(asset.load_model()))
        reports[name] = result.report(reference, horizons=(16, 50, 150, reference.control_intervals))
        print(f"{name} RSI: {int(result.mask.sum())}/{reference.num_states}", flush=True)
    (args.output / "rsi_qualification.json").write_text(json.dumps(reports, indent=1) + "\n")


def add_reference_arguments(parser):
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--clip", default=DEFAULT_CLIP)
    parser.add_argument("--window", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        help="Keep clip frames FIRST..LAST (inclusive) as the whole reference")


def main():
    parser = argparse.ArgumentParser(description=prepare.__doc__)
    add_reference_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
