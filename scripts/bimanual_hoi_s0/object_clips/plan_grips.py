"""Support graph and automatic grip plan of one clip. No GPU.
usage (env.sh sourced with DEXGYM_CUBE1_TIME_STRETCH=1, via host.sh): plan_grips.py LIBRARY CLIP [OUT.json]"""
import json
from pathlib import Path
import sys

import torch

from dexgym.tasks.direct.bimanual_hoi_s0.hand_engagement import HandEngagement
from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.sim_batch import ObjectSurface
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.geometry import HandObjectGeometry
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.mesh_distance import MeshSignedDistance
from dexgym.tasks.direct.bimanual_hoi_s0.support import TableSupport
from dexgym.tasks.direct.bimanual_hoi_s0.support_graph import grip_plan, load_frames, rest_intervals, segments, support_labels

library, clip = Path(sys.argv[1]).resolve(), sys.argv[2]
asset, model, ref, _ = open_reference(library, clip)
layout, cpu = Layout(model, object_asset=asset), torch.device("cpu")
geometry = HandObjectGeometry(model, mesh_distance=MeshSignedDistance(ObjectSurface(model, layout, cpu), spacing_m=.002))
engaged = HandEngagement(geometry, ref, cpu).weight.numpy()
table = TableSupport(model, layout, ref, cpu)
label = support_labels(engaged, table.resting.numpy())
for s in segments(label):
    print(f"SEGMENT {s.first:4d}-{s.last:4d} {s.name}")
rest = rest_intervals(label, ref.object_pose_ref)
plan = dict(rest=rest, hands=grip_plan(label, table.lowest_ref.numpy(), rest=rest))
for side, entry in plan["hands"].items():
    entry["loads"] = load_frames(ref.object_pose_ref, range(entry["carry"][0], entry["carry"][1] + 1))
    print("PLAN", side, entry)
print("PLAN rest", plan["rest"])
if len(sys.argv) > 3:
    Path(sys.argv[3]).write_text(json.dumps(plan))
