"""Render synchronized Cube1 reference, zero-residual, and PPO pose records."""
import argparse
import json
from pathlib import Path
import numpy as np

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.ppo_evaluate import kinematic_trace
from dexgym.tasks.direct.bimanual_hoi_s0.ppo_render import MovieRenderer, stack
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import load_cube1_reference

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--end", type=int)
    args = parser.parse_args()
    model = load_object_asset("cube1").load_model()
    reference, _ = load_cube1_reference(args.library, model)
    target = kinematic_trace(reference, 0, reference.control_intervals)
    renderer = MovieRenderer(model, np.median(target["actual_object_pose"][:, :3], axis=0))
    output = args.evaluation / "video"
    output.mkdir(exist_ok=True)
    roles = [("reference", "Cube1 | kinematic reference", target)]
    for role in ("zero", "ppo"):
        with np.load(args.evaluation / f"native_full_{role}.npz", allow_pickle=False) as data:
            if float(data["gravity_g"]) != 1.0 or not np.array_equal(data["trace_reference_indices"], target["frame_index"]):
                raise ValueError("Replay does not share the reference and 1g evaluation time axis")
            roles.append((role, f"Cube1 | 1g physical execution | {role}", dict(data)))
    results = {}
    try:
        for name, title, data in roles:
            media = output / f"{name}.mp4"
            results[name] = renderer.render(data, media, title, end=args.end)
        stack([output / f"{key}.mp4" for key in results], output / "reference_zero_ppo_sync.mp4",
              "Cube1 1g evaluation | reference, zero residual, PPO")
    finally:
        renderer.close()
    (output / "manifest.json").write_text(json.dumps(results, indent=2) + "\n")

if __name__ == "__main__":
    main()
