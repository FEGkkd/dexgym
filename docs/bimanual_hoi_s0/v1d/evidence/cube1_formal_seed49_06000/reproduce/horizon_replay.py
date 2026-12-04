"""Evaluate a checkpoint at 1g on fixed 3-second Cube1 windows."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.cube1_formal import reward_settings
from dexgym.tasks.direct.bimanual_hoi_s0.cube1_reward_ab import shared_starts
from dexgym.tasks.direct.bimanual_hoi_s0.cube1_tracking import make_env
from dexgym.tasks.direct.bimanual_hoi_s0.ppo_evaluate import physical_case
from dexgym.tasks.direct.bimanual_hoi_s0.ppo_train import load_checkpoint_models
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import load_cube1_reference

library, qualification, checkpoint, out = map(Path, sys.argv[1:])
report = json.loads((out/"review.json").read_text())
asset = load_object_asset("cube1")
reference, _ = load_cube1_reference(library, asset.load_model())
starts = shared_starts(qualification, reference)
actor, _, payload = load_checkpoint_models(checkpoint, "cpu")
assert payload["reference_sha256"] == reference.sha256 and payload["update"]==report["update"]
horizon=150
eligible=starts[starts+horizon < reference.num_states]
fixed=eligible[np.linspace(0,len(eligible)-1,6,dtype=int)]
env=make_env(asset.load_model(),reference,starts,1,1.,device="cpu",reward_config=reward_settings(report["reward"]))
with torch.inference_mode():
    env.set_curriculum(horizon,1.)
rows=[]
for start in fixed:
    trace, item, _=physical_case(env,int(start),horizon,actor)
    if item["numerical_failure"] or item["clock_discontinuities"] or item["mid_episode_resets"]:
        raise RuntimeError("Invalid 1g replay trace")
    np.savez_compressed(out/f"native_3s_{start:04d}_ppo.npz",**trace)
    rows.append(item)
result=dict(update=report["update"],gravity_g=1.,checkpoints=str(checkpoint),windows=rows,
            windows_completed=sum(r["complete"] for r in rows),
            windows_precision_pass=sum(r["tracking_gate_pass"] for r in rows), window_count=len(rows))
(out/"native_3s_report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
for r in rows:
    print(r["start_frame"],r["observed_control_intervals"],r["tracking_gate_pass"],r["unexpected_drops"])
print("TOTAL",result["windows_completed"],result["windows_precision_pass"],result["window_count"])
