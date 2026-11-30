"""Compare the legacy and 3 mm sampled profiles with the same simulated Actor."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from ..p02.model import RobotModel
from ..v1.learning.adapter import Actor
from ..v1.learning.train import json_file
from ..v1.task.physics import ServoProfile, signature
from .formal_eval import Evaluation
from .formal_physics import NativeSampledGeometry, THREE_MM, build_command, penetration_limit_m
from .formal_task import OBS_DIM
from .formal_train import sha


def sphere_query(library, radius, offset, coordinates):
    model = mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody>
      <geom type="sphere" size="{radius}"/>
      <body pos="{offset} 0 0"><joint type="slide" axis="1 0 0"/>
        <geom type="sphere" size="{radius}"/>
      </body>
    </worldbody></mujoco>""")
    rob = SimpleNamespace(model=model, q_indices=[0], geom_a=[0], geom_b=[1],
                          radius=[model.geom_rbound.sum()])
    geometry = NativeSampledGeometry(rob, library, 1)
    q = torch.tensor(coordinates, dtype=torch.float32)[:, None]
    active = torch.ones(len(q), dtype=torch.bool)
    gap, allowed = geometry(q, active, static=True, max_depth_m=penetration_limit_m(THREE_MM))
    return gap, allowed.tolist()


def boundary_controls(library):
    gaps, allowed = sphere_query(library, .01, .02, [-.0029, -.0031, 0., float("nan")])
    exact, inclusive = sphere_query(library, .0015, 0., [0.])
    if allowed != [True, False, True, False] or inclusive != [True] or torch.isfinite(gaps[3]):
        raise RuntimeError("Boundary controls failed for bounded simulation penetration")
    np.testing.assert_allclose(gaps[:3], [-.0029, -.0031, 0.], atol=1e-8, rtol=0)
    np.testing.assert_allclose(exact, [-.003], atol=1e-8, rtol=0)
    return {"gap_mm": [-2.9, -3.1, 0., None, -3.], "admitted": [*allowed, *inclusive]}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("model", "catalog", "library", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not args.library.exists():
        subprocess.run(build_command(args.library.parent, args.library.name), check=True)
    controls = boundary_controls(args.library)
    robot = RobotModel(args.model)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if saved["reset_sampler"]["catalog_and_model_evidence"]["model"] != sha(args.model):
        raise ValueError("Comparison must use the checkpoint's signed robot")
    actor = Actor(OBS_DIM).cuda().eval()
    actor.load_state_dict(saved["modules"]["actor"])
    results = []
    reference = None
    for limit in (None, THREE_MM):
        evaluation = Evaluation(robot, args.catalog, args.library, args.workers, max_penetration_mm=limit)
        if signature(robot, ServoProfile())["sha256"] != evaluation.manifest["servo_signature_sha256"]:
            raise ValueError("Evaluation Servo differs from signed Validation references")
        cohort = (evaluation.starts.tolist(), evaluation.lengths.tolist())
        if reference is not None and cohort != reference:
            raise RuntimeError("Comparison requires the same Validation starts and interval counts")
        reference = cohort
        rows = [evaluation.run(actor, saved["iteration"], policy) for policy in ("B0", "B54")]
        print({"max_penetration_mm": limit, "completed": [r["scored_frames"] for r in rows]}, flush=True)
        results.extend(rows)
        del evaluation
    json_file(args.output, {
        "scope": "DIAGNOSTIC_ONLY_MUJOCO_SAMPLED_PENETRATION",
        "checkpoint_sha256": sha(args.checkpoint),
        "catalog_sha256": sha(args.catalog / "manifest.json"),
        "geometry_library_sha256": sha(args.library),
        "checkpoint_actor_optimizer_updates": saved["reset_sampler"]["optimizer_steps"].get("actor", 0),
        "cohort_start_and_length": [{"start": start, "length": length}
                                    for start, length in zip(*reference, strict=True)],
        "boundary_controls": controls,
        "results": results,
    })


if __name__ == "__main__":
    main()
