"""Bind an existing S0 kinematic library to a verified servo-only model update."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile

import mujoco
import numpy as np

from dexgym.tasks.direct.marvin54_s0.io import clip_paths, write_json
from dexgym.tasks.direct.marvin54_tracking.model import sha256, validate_drive_only_model


def verify_geometry(before, after):
    validate_drive_only_model(before, after)
    old, new = [mujoco.MjModel.from_xml_path(str(path)) for path in (before, after)]
    names = [old.joint(i).name for i in range(old.njnt)]
    if len(names) != 54 or names != [new.joint(i).name for i in range(new.njnt)]:
        raise ValueError("The model must preserve all 54 joints in order")
    for field in ("jnt_range", "jnt_axis", "jnt_pos", "body_pos", "body_quat", "geom_pos",
                  "geom_quat", "geom_size", "geom_contype", "geom_conaffinity", "site_pos",
                  "site_quat", "mesh_vert", "mesh_face", "mesh_pos", "mesh_quat",
                  "actuator_ctrlrange", "key_qpos"):
        np.testing.assert_array_equal(getattr(old, field), getattr(new, field), err_msg=field)
    return names


def rebind(old, new, source, output, workers):
    names = verify_geometry(old, new)
    old_hash, new_hash = sha256(old), sha256(new)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".marvin54_rebind_") as tmp:
        staging = Path(tmp) / "library"
        staging.mkdir()
        counts = {}
        for split in ("train", "val", "test"):
            inputs = clip_paths(source / f"{split}.json")
            destinations = [Path(split) / path.name for path in inputs]
            if len(destinations) != len(set(destinations)):
                raise ValueError(f"Repeated clip filenames in {split}")
            (staging / split).mkdir()

            def copy_clip(pair):
                origin, dest = pair
                with np.load(origin, allow_pickle=False) as clip:
                    if list(clip["joint_names"]) != names or clip["model_sha256"].item() != old_hash:
                        raise ValueError(f"Motion does not bind to the previous model: {origin}")
                    fields = dict(clip)
                fields["model_sha256"] = np.asarray(new_hash)
                np.savez_compressed(staging / dest, **fields)

            with ThreadPoolExecutor(max_workers=workers) as executor:
                list(executor.map(copy_clip, zip(inputs, destinations, strict=True)))
            write_json(staging / f"{split}.json", [str(output / dest) for dest in destinations])
            counts[split] = len(inputs)
            print(split, counts[split], flush=True)
        write_json(staging / "provenance.json", {
            "source_library": str(source),
            "source_model": str(old),
            "source_model_sha256": old_hash,
            "model": str(new),
            "model_sha256": new_hash,
            "clip_counts": counts,
            "operation": "Retain reference arrays and bind to a verified servo/gravity-compensation update",
        })
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_model", type=Path)
    parser.add_argument("calibrated_model", type=Path)
    parser.add_argument("source_library", type=Path)
    parser.add_argument("output_library", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    rebind(args.previous_model.resolve(), args.calibrated_model.resolve(), args.source_library.resolve(),
           args.output_library.resolve(), args.workers)


if __name__ == "__main__":
    main()
