"""Compare shaping sensitivity on the physically missed reference-close steps."""
import json
import sys
from pathlib import Path

import numpy as np
from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.ppo_evaluate import angular_error, relative_pose
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import load_cube1_reference

lib, path = map(Path, sys.argv[1:])
reference, _ = load_cube1_reference(lib,load_object_asset("cube1").load_model())
report=json.loads((path/"review.json").read_text())
with np.load(path/"native_full_ppo.npz",allow_pickle=False) as src:
    data=dict(src)
with np.load(path/"contact_audit.npz",allow_pickle=False) as src:
    ca=dict(src)
ids=data["frame_index"][1:]
assert np.array_equal(ids,ca["frame_index"])
rel=relative_pose(data["actual_wrist_pose"][1:],data["actual_object_pose"][1:,None])
ref=relative_pose(reference.wrist_pose_ref[ids],reference.object_pose_ref[ids,None])
op=np.linalg.norm(rel[...,:3]-ref[...,:3],axis=-1)
ort=angular_error(rel[...,3:].reshape(-1,4),ref[...,3:].reshape(-1,4)).reshape(-1,2)
right_cont=ca["regional_loaded_contact"][:,:,1].any(axis=(1,2))
right_near=ca["reference_regional_gap_mm"][:,1].min(axis=-1)<=2.
cfg=report["reward"]
old=cfg["relative_position_m"]
missed=right_near & ~right_cont
sensitivity={}
for name, mask in (("reference_close_missed",missed),("reference_close_contact",right_near & right_cont)):
    err=op[mask,1]
    rot=ort[mask,1]
    if not len(err):
        continue
    def grad(s):
        return float(np.exp(-err/s-rot/cfg["relative_rotation_rad"]).mean()/s)
    wrist=data["wrist_command_residual_mm"][1:,1][mask]
    wrist_rot=data["wrist_command_residual_deg"][1:,1][mask]
    sensitivity[name]=dict(n=len(err),right_relative_position_norm_mm=np.percentile(err*1000,[25,50,75,90]).tolist(),
        right_relative_rotation_deg=np.percentile(np.rad2deg(rot),[50,90]).tolist(),old_gradient=grad(old),
        proposed_25mm_gradient=grad(.025),proposed_30mm_gradient=grad(.030),
        right_actual_wrist_distance_cap_pct=100*float((wrist>=19.9).mean()),
        right_actual_wrist_rotation_cap_pct=100*float((wrist_rot>=9.95).mean()))
(path/"relative_contact_sensitivity.json").write_text(json.dumps(sensitivity,indent=2)+"\n")
print(json.dumps(sensitivity,indent=2))
