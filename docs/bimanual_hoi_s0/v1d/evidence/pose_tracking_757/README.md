# Qualification of the 757-dimensional pose-tracking contract

Source commit `4ce6699c236ebfce57a1002b7c950f8f5c658e42` removes explicit contact goals and reward shaping. The input reference and the 165-piece collision scene are the fixed V1-D versions.

- Ubuntu passed 46 task tests. D4 passed Native/Warp parity, partial reset isolation, 64 × 1,000 control cycles, the scaling sweep, overflow detection, and GPU transfer profiling. Maximum absolute reward error against the independent NumPy/SciPy implementation was 1.83 × 10⁻⁷. Native/Warp total reward differed by at most 0.02924 across the four contact-rich probes.
- Genuine RSL-RL smoke training completed 32 updates from fresh weights, then four more after resuming the new checkpoint. Both networks changed. Across 18,432 transitions all logged quantities were finite and no overflow or solver fault was logged. Checkpoint digests are in `ppo_pose_smoke_validation.json`.
- Independent Native evaluation loaded the resumed checkpoint and executed 50 of 50 intervals from frame 50 at 1g. Position RMSE was 6.18 mm versus 7.18 mm for zero residual. Rotation RMSE was 12.66° versus 11.61°. These are 1 s smoke measurements.
- Independent source and CPU review verified contact-label isolation, the retained 12 geometric distances, reward invariance to ordinary contact measurements, physical safety checks, and checkpoint compatibility enforcement. See [the reviewer receipt](independent_review/NO_CONTACT_POLICY_REVIEW.md).

The full-episode tracking thresholds belong to D7.
