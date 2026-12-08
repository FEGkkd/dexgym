"""Render the kinematic DexGym Cube1 reference of one v3 clip (what the policy is asked to track)."""

import sys
from pathlib import Path

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import load_cube1_reference
from dexgym.tasks.direct.bimanual_hoi_s0.reference.video import ReplayVideo

library, clip, output = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
asset = load_object_asset("cube1")
model = asset.load_model()
reference, _ = load_cube1_reference(library, model, clip)
for name, azimuth, elevation in (("view_a", 132., -15.), ("view_b", 222., -35.)):
    with ReplayVideo(model, reference, output / f"{name}.mp4", f"DexGym Cube1 reference {clip}") as video:
        video.camera.azimuth, video.camera.elevation, video.camera.distance = azimuth, elevation, .45
        video.kinematic(Layout(model))
