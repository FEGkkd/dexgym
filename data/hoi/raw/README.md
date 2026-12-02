# Raw human hand and object motion

`phase5_pilot_01_C_frames_0841_0856.npz` contains 16 consecutive frames from Cube1 rotation recording `20261201T110844.550904Z-d87060c7`. Original frame IDs are 841–856 inclusive. The first and last RGB timestamps span 0.500 s. Both hands and the object pass the source automatic checks in every frame. Cube1 orientation is AprilTag-confirmed on all 16 frames.

The excerpt comes from `~/hoi_ws/hoi_mocap/outputs/phase5_1/integrated_motion/C/motion.npz`. Its source archive SHA-256 is `cdbcc225dcf5c964d1a0f1a7240b4281744b28c4f7adc36c2369324692029689`. The excerpt SHA-256 is `ca5632e467de28033b3efed86241b8e915b9fa5fb6b9e7508e4d0ef51634e83c`.

| Field | Shape | Meaning |
| --- | --- | --- |
| `joints_3d_camera_raw` | `[16, 2, 21, 3]` | AnyHand human skeleton estimates before RGB-D translation correction, in meters |
| `joints_3d_camera` | `[16, 2, 21, 3]` | Depth-aligned human skeleton estimates, in meters |
| `object_pose` | `[16, 4, 4]` | Homogeneous transform from Cube1's CAD frame to the RGB optical frame, with translation in meters |
| `timestamps`, `depth_timestamps` | `[16]` each | Original RGB and depth timestamps in nanoseconds |
| `hand_order`, `joint_names`, `skeleton_edges` | | Axis labels and skeleton connectivity |

The RGB optical frame has +X right, +Y down and +Z forward. The hand axis is left then right. Cube1 is centered at its CAD origin and its local Z axis follows the 100 mm dimension. The archive also carries camera calibration, wrist transforms, source row indices and quality flags.

```python
import numpy as np

with np.load("phase5_pilot_01_C_frames_0841_0856.npz", allow_pickle=False) as clip:
    hands = clip["joints_3d_camera"]
    cube_to_rgb = clip["object_pose"]
    elapsed_s = (clip["timestamps"] - clip["timestamps"][0]) / 1e9
```

The sequence is suitable for replay and coordinate checks. Its estimated hand mesh reaches about 22 mm inside the Cube1 box in the worst frame, so physical contact supervision needs separate validation.
