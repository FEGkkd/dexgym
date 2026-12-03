# P2 3-second curriculum and full-motion evaluation

Seed 49 resumed its P1 checkpoint for 100 updates in 150-step windows at 1.00g. It reached 200 updates and 1,638,400 control transitions across P1 and P2. All six fixed 3 s evaluation windows were legal initializations. The policy improved matched-interval mean position RMSE by 12.87 mm and rotation RMSE by 1.42° relative to zero residual. Both the policy and zero residual completed 0 of 6 windows, so the P2 promotion gate failed. The 8 s evaluation records a longer-window attempt using the same checkpoint.

| Frame-zero Native case | Intervals observed | Time |
| --- | ---: | ---: |
| Zero residual | 23 / 1,232 | 0.46 s |
| P1 checkpoint | 36 / 1,232 | 0.72 s |
| P2 checkpoint | 137 / 1,232 | 2.74 s |
| P2 with the wrist residual suppressed | 40 / 1,232 | 0.80 s |
| P2 with the finger residual suppressed | 56 / 1,232 | 1.12 s |

The P2 evaluation reached the sustained rotation failure condition at frame 137. Position error at termination was 27.62 mm and rotation error was 98.36°. Over the 137 observed controls, position RMSE was 12.22 mm and rotation RMSE was 67.60°. The object accumulated 187.79° of rotation while the reference accumulated 204.19°. Its instantaneous orientation still diverged. The matched perturbed cases reached 138 steps for translation and 134 steps for rotation. The policy altered its initial actions under the same reference target.

The independent Native audit monitored object state and external wrenches at the actual solver boundary. It confirms the first task failure at frame 137 and recorded all 12,320 solves, zero mid-episode resets and no writes to the object between solves. The audit continued after the task failure and recorded a drop at frame 178. D7 uses frame 137 as its reported terminal coverage.

- Normal-gravity window and full-attempt reports are recorded beside this file.
- [Synchronized comparison](d7_pose_seed49_p2_a/videos/reference_zero_ppo_sync.mp4) labels the kinematic reference and the two physical executions.
- The P2 checkpoint is the longest frame-zero policy observed in this experiment. Its SHA-256 is recorded in `d6_pose_p2_artifact_sha256.txt`. The checkpoint itself is on the Ubuntu run host at `/home/ubuntu/dexgym/worktrees/bimanual-hoi-v1d/artifacts/bimanual_hoi_s0/v1d/d6_pose_seed49_p2_a/latest.pt`.
