"""Recompute object-score terms and action diagnostics on a fixed physical trace."""
import json
from math import pi
from pathlib import Path
import sys

import numpy as np
from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import load_cube1_reference

library, trace_path = map(Path, sys.argv[1:])
reference, _ = load_cube1_reference(library, load_object_asset("cube1").load_model())
with np.load(trace_path, allow_pickle=False) as source:
    data = dict(source)
ids = data["frame_index"][1:]
twist = data["actual_object_twist"][1:] - reference.object_twist_ref[ids]
errors = np.stack([data["position_mm"][1:] / 1000, np.deg2rad(data["rotation_deg"][1:]),
    np.linalg.norm(twist[:, :3], axis=-1), np.linalg.norm(twist[:, 3:], axis=-1)], axis=-1)
parameters = json.loads((trace_path.parent / "review.json").read_text())["reward"]
if parameters["object_term_weights"] is not None:
    raise ValueError("Sensitivity comparison expects the multiplicative object reward")
scales = np.asarray([parameters[k] for k in ("position_m", "rotation_rad", "linear_velocity_m_s", "angular_velocity_rad_s")])
weighted = np.exp(-errors / scales)
score = weighted.prod(axis=-1)
candidates = {}
for i, proposed in ((0,.045),(1,pi/6),(2,float(scales[2])+.15),(3,5.)):
    modified = scales.copy()
    modified[i] = proposed
    new = np.exp(-(errors/modified).sum(axis=-1))
    key = ("position","rotation","linear_velocity","angular_velocity")[i]
    candidates[key] = dict(scale=proposed, mean_score=float(new.mean()),
        mean_position_gradient_per_m=float(new.mean() / modified[0]),
        low_score_percent=100 * float((new < .01).mean()))
np.set_printoptions(precision=4,suppress=True)
sample = data["sampled_action"].reshape(len(ids),-1)
groups = (sample[:,:40],sample[:,40:46],sample[:,46:52])
result = dict(frames=int(len(ids)), normalized_error_p50=np.percentile(errors/scales,50,axis=0).tolist(),
    normalized_error_p90=np.percentile(errors/scales,90,axis=0).tolist(), mean_terms=weighted.mean(axis=0).tolist(),
    current_mean_score=float(score.mean()), current_position_gradient_per_m=float(score.mean()/scales[0]),
    low_score_percent=100*float((score < .01).mean()), candidates=candidates,
    action_at_or_beyond_0_999_percent=[100*float((np.abs(g)>=.999).mean()) for g in groups],
    issued_wrist_translation_mm_p95=np.percentile(data["wrist_command_residual_mm"][1:],95,axis=0).tolist(),
    issued_wrist_rotation_deg_p95=np.percentile(data["wrist_command_residual_deg"][1:],95,axis=0).tolist())
print(json.dumps(result,indent=2))
