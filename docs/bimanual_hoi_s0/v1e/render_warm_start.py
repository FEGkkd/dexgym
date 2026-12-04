"""Render the kinematic reference and both actual 1g Native rollouts."""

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
    for name in ("library", "ppo", "warm_start", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    model = load_object_asset("cube1").load_model()
    ref, _ = load_cube1_reference(args.library, model)
    target = kinematic_trace(ref, 0, ref.control_intervals)
    roles = [("reference", "Kinematic reference", target)]
    for label, title, file in (("ppo6000", "Native execution at 1g | PPO6000", args.ppo),
                               ("warm_start", "Native execution at 1g | PPO warm-start", args.warm_start)):
        with np.load(file, allow_pickle=False) as data:
            if float(data["gravity_g"]) != 1 or not np.array_equal(data["trace_reference_indices"],
                                                                  target["frame_index"]):
                raise ValueError(f"{label} differs in gravity or reference timeline")
            roles.append((label, title, dict(data)))
    args.output.mkdir(parents=True, exist_ok=True)
    rendered = {}
    renderer = MovieRenderer(model, np.median(target["actual_object_pose"][:, :3], axis=0))
    try:
        for label, title, values in roles:
            media = args.output / f"{label}.mp4"
            rendered[label] = renderer.render(values, media, f"Cube1 | {title}")
        movie = args.output / "reference_ppo6000_warm_start.mp4"
        stack([args.output / f"{label}.mp4" for label, _, _ in roles], movie,
              "Cube1 tracking | reference, PPO6000, PPO warm-start")
    finally:
        renderer.close()
    (args.output / "manifest.json").write_text(json.dumps(rendered, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
