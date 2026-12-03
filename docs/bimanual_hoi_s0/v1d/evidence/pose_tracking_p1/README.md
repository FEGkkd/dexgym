# P1 100-update experiment

Seed 49 trained on 128 CUDA worlds at normal gravity for 100 PPO updates and 819,200 control transitions. The training run took 532.91 seconds on the Ubuntu RTX 5090. It started with fresh parameters under the 757-dimensional contract at source commit `4ce6699c236ebfce57a1002b7c950f8f5c658e42`. The clean-worktree record and checkpoint digest are included.

| Native evaluation | Zero residual | PPO |
| --- | ---: | ---: |
| Complete 1 s windows | 5 / 6 | 5 / 6 |
| Windows satisfying tracking thresholds | 1 / 6 | 2 / 6 |
| Frame-zero physical coverage before terminal failure | 23 / 1,232 | 36 / 1,232 |
| Translation perturbation coverage before terminal failure | 22 / 1,232 | 37 / 1,232 |
| Rotation perturbation coverage before terminal failure | 26 / 1,232 | 36 / 1,232 |

Across the six matched observed windows, position RMSE improved by an average of 8.85 mm and rotation RMSE by 4.67°. The policy met the preregistered P1 promotion conditions. It stopped after 0.72 s in the frame-zero full-motion attempt because its rotation error exceeded the sustained threshold. Suppressing the wrist residual reduced coverage to 11 intervals. Suppressing the finger residual yielded 34 intervals. Those trials diagnose reliance on the trained output channels.

The independent audit observed the same policy failure at frame 36, with zero resets and no object state writes or forces outside the solver. Its run intentionally continued with finite states after failure as a physical integrity check. Only the pre-failure controls represent the policy's valid tracking coverage.

[Sync video](d7_pose_seed49_p1_a/videos/reference_zero_ppo_sync.mp4) shows kinematic reference, zero-residual execution, and learned execution on the same 24.64 s timeline. Panels label the intervals without observed physics after termination.
