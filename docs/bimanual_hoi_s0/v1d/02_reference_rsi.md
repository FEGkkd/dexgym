# D2 Reference and physical initialization

The V1-D task uses the full 1,233-state `Remote_Control_0820_fwd--take01` recording at 50 Hz. The last state is at 24.64 s. The frozen NPZ SHA256 is `703f43756d434611830e93815ea4b015bf48adb7e6e7dacf8ce55d3a4c5fdf33`.

The loader verifies the file bytes, timestamp grid, named 40-channel joint bijection, left/right hand order, finite arrays, unit XYZW quaternions and rotation continuity. It retains the archived finger velocities after checking the finite difference. Wrist and object twists use world-frame linear velocity and an SO(3) log map of the relative world rotation. The endpoints use their one adjacent interval. Interior velocities average adjacent intervals using their time spacing. The loader exposes read-only arrays and the motion statistics record speed, acceleration and trajectory extent.

Geometry screening checks the joint limits and the archived maximum penetration across the object, same-hand and inter-hand channels. A candidate must start below or at 2 mm. It must also have enough consecutive reference ticks left for the requested curriculum window. The physical probe checks pose, velocity, command history and contact depth at reset. It executes one actual 20 ms cycle with the next named target. The short probe uses the V1-A safety bounds of 10 mm for peak penetration, 0.75 m/s for the first change in object linear velocity after subtracting gravity, and 40 rad/s for the ending angular speed. It preserves eligibility for starts whose short-term physical boundary is valid even when later zero-residual tracking fails.

The geometric contact labels represent intended contact regions and the subset within 2 mm of a surface. Real MuJoCo hand/object contacts and normal forces are measured separately. The replay uses one explicit physical reset and then 1,232 successive reference goals from k+1 onward for a full-window attempt. Solver-boundary probes check for object state writes, unexpected external wrenches and the duration of each actual physical solve.

Run from the DexGym root in its host simulation environment.

```bash
MUJOCO_GL=egl bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.reference.audit \
  --backend both --video --output artifacts/bimanual_hoi_s0/v1d/d2_reference
```

The output directory includes `reference_audit.json`, `reference_statistics.json`, `rsi_qualification.json`, `zero_residual_report.json`, untruncated numeric traces and videos when requested. Each backend stores its training-facing RSI indices in `eligible_start_ids_by_control_horizon` using the number of control intervals as a string key. The replay status `EXECUTED` describes successful execution of the physical test. Tracking errors, sustained loss of support and time-axis coverage are reported separately.
