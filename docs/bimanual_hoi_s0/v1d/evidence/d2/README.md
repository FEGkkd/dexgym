# D2 Ubuntu reference and zero-residual baseline

Both backends opened the pinned 1,233-state file with SHA-256 `703f43756d434611830e93815ea4b015bf48adb7e6e7dacf8ce55d3a4c5fdf33` and loaded all 165 remote-control collision geoms. The replay adapter is from DexGym commit `b49a451`. The remote detached checkout retained the frozen base identity while loading the staged source overlay. The JSON files record the commands and runtime.

| Check | Native | CUDA Warp |
| --- | ---: | ---: |
| Geometry-valid reference states | 1,230 / 1,233 | 1,230 / 1,233 |
| Legal restart states including the horizon restriction | 1,229 / 1,233 | 1,229 / 1,233 |
| Eligible starts, 50 / 150 / 400 / 1,232 intervals | 1,180 / 1,080 / 831 / 1 | 1,180 / 1,080 / 831 / 1 |
| Legal frame-zero restart | Yes | Yes |
| Audited full-run physics solves | 12,320 | 12,320 |
| First sustained drop under the D2 criterion | 0.40 s | 0.38 s |
| Mid-episode resets | 0 | 0 |
| Solver errors | 0 | 0 |

The full runs used normal gravity and continued free-body simulation after the drop to record the failure. D2 qualifies reference parsing, initialization, and the zero-residual baseline. Starting legally was insufficient for a full zero-residual episode to maintain the grasp. The physics trace and video files live on the Ubuntu run host under `/home/ubuntu/dexgym/worktrees/bimanual-hoi-v1d/artifacts/bimanual_hoi_s0/v1d/`. The videos in the `d2_reference` folder are from the first instrumented run. The JSON files here come from `d2_final`, which used an expanded contact buffer.
