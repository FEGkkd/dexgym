# Remote controller collision geometry

The paused Round 3 E3b run loads `remote_control-a40d7079b9ab`. Its run manifest and the rendered MJCF agree on the scene hash and 165 active collision meshes. MuJoCo loaded all 165 on the same rigid body. The image shows the visual mesh, the assembled collision pieces from an identical camera, and an exploded model with piece translations applied only in the renderer.

## Asset lineage

1. BiHOI recorded the source under `hoi_mocap/outputs/bihoi/visualizations/Remote_Control_0820_fwd--take01/inhand_50hz/asset`. This directory contains `visual.ply`, `mesh.stl`, and the single-hull `object.xml` bound to `collision_hull.stl`. The STL preserves the BiHOI object frame and metre scale. Its hash matches the source mesh in the decomposition record.
2. DexGym registered the corrected compound collision scene in commit `656f66b`. The decomposition record lists version `1.0.7`, threshold `0.014`, and 165 convex pieces. The archived configuration contains no complete generation command or random seed. The scene loads `remote_convex_000.stl` through `remote_convex_164.stl` as separate geoms attached to the same free object body.
3. On the 70,000-sample occupancy audit, the estimated overfilled volume fell from 65.86 cm³ with the single hull to 2.58 cm³ with the compound. The estimated volumetric IoU against the source improved from 0.352 to 0.926. These numbers describe shape coverage in the archived audit.

[Registered asset](../../../../source/dexgym/tasks/direct/bimanual_hoi_s0/assets/remote_control/asset_manifest.json) · [Decomposition record](../../../../source/dexgym/tasks/direct/bimanual_hoi_s0/assets/remote_control/collision_model.json) · [Render provenance](evidence/remote_collision_render_provenance.json)

![Original mesh, 165 assembled collision pieces, and exploded view](evidence/remote_controller_165_convex_pieces.png)

The PNG, render script and log are archived at `/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/v1g_round3_seed49/remote_collision_visualization/`.
