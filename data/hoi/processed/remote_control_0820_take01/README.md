# Remote Control 0820 bimanual reference

**Use this exact `reference.npz` as the reference trajectory for subsequent Bimanual HOI S0 remote-control task design and training.**

This reference covers all 1,233 states of `Remote_Control_0820_fwd--take01` at 50 Hz. Reference timestamps run from 0 to 24.64 s inclusive. The hand order is left, then right. The object asset ID is `remote_control-a40d7079b9ab`.

- Source motion is `hoi_mocap/outputs/bihoi/visualizations/Remote_Control_0820_fwd--take01/inhand_50hz/motion.npz` (SHA-256 `aa2252d3106d669fe1386757c9f244f97e12b9f52e22fd278448ff71534801e5`).
- The trajectory uses the corrected 165-piece convex collider, two finger-only inter-hand passes around 1.24 s and 0.22 s, and the final hand–object pass over 22.92–23.88 s. The final pass adjusts finger angles and wrist translation with a maximum wrist displacement of 1.16 mm. Object poses and timestamps are byte-identical to the previous reference. [Official TopoRetarget version](https://github.com/wuji-technology/toporetarget/commit/039c54022016a882ef8d3a6d34b4578aee7cb51f)
- At 23.712 s the convex-collider penetration decreased from 7.39 mm to 1.44 mm. Across the adjusted window, all 481 samples at 500 Hz stay within 2 mm for both the MuJoCo collider and the sampled original mesh. The window retains 1,801 of 1,825 prior geometric proximity events at 500 Hz. [Exact substep comparison](substep_23712.png)
- The full-sequence 500 Hz MuJoCo recheck found a peak inter-hand penetration of 1.15 mm and three hand–object frames above 2 mm, all outside the adjusted window. Contact labels denote geometric proximity within 2 mm of the object surface. [Verification report](report.json)

| Field | Shape | Meaning |
| --- | --- | --- |
| `q_ref`, `qd_ref` | `[1233, 40]` each | Robot finger joint position and velocity in radians and radians per second, ordered by `joint_names` |
| `wrist_pose_ref` | `[1233, 2, 7]` | Left and right wrist poses in the DexGym scene, XYZ in meters followed by an XYZW quaternion |
| `object_pose_ref` | `[1233, 7]` | Remote control pose in the same convention |
| `hand_points_ref`, `hand_points_human` | `[1233, 2, 21, 3]` each | Robot and human hand landmarks in scene coordinates, in meters |
| `timestamps`, `frame_ids` | `[1233]` each | Reference time in seconds and reference frame index |
| `contact_mask`, `contact_valid` | `[1233, 2, 6]` each | Intended contact regions and the subset within 2 mm, ordered thumb, index, middle, ring, pinky, palm |
| `native_geometry_peak_depth_m` | `[1233, 3]` | Peak hand-object, same-hand, and inter-hand penetration in meters during the 500 Hz kinematic check |

`reference.npz` has SHA-256 `703f43756d434611830e93815ea4b015bf48adb7e6e7dacf8ce55d3a4c5fdf33`.

```python
import numpy as np

with np.load("reference.npz", allow_pickle=False) as reference:
    fingers = reference["q_ref"]
    wrists = reference["wrist_pose_ref"]
    object_pose = reference["object_pose_ref"]
```
