# V1-G full-surface reference at 6,000 updates

Seed 49 trained from scratch with 4,096 MuJoCo Warp environments to iteration 6,000. The experiment used the single V1-G Actor, the existing 165-part Remote Controller collision model, and normal gravity. The supplied full-surface reference contains 1,233 states at 50 Hz, for 1,232 control intervals over 24.64 s. Its wrist and object trajectories match the previous solver-compatible version.

The 500-update world-model warmup was followed by joint online training. The run collected 49,152,000 valid physical control intervals and 491,520,000 solver substeps outside prefill. The final checkpoint recorded 5,500 Actor updates, 110,000 Critic updates, and 30,000 world-model updates. Logged training-loop wall time was 3,713 s. The configured per-axis exploration magnitudes were 0.025 rad for fingers, 2 mm for wrist translation, and 1° for wrist rotation. The existing physical-scale action regularization was used throughout.

## Physical evaluation at 1g

The same iteration-6,000 Actor and its saved normalizer executed five nominal frame-zero trials on each backend. The scheduled Native milestone rollout is trial one. The remaining nine trials use the same verified Actor export. Each trial starts from the nominal frame-zero state and ends at the first physical termination or the natural end of the reference.

| Backend | Completed / precision pass | Drop time in all five attempts | Object position RMSE / P95 | Object rotation RMSE / P95 |
|---|---|---:|---:|---:|
| Native MuJoCo | 0/5 / 0/5 | 18 controls, 0.36 s | 84.97 / 172.51 mm | 82.54° / 143.23° |
| MuJoCo Warp | 0/5 / 0/5 | 15 controls, 0.30 s | 81.65 / 184.77 mm | 65.93° / 101.03° |

Errors are pooled over observed intervals including termination. At the shared first 15 controls, position RMSE was 59.05 mm in Native and 81.65 mm in Warp. Rotation RMSE was 67.52° and 65.93°, respectively. All ten trials ended in a drop. All passed the graded penetration constraints. Peak hand–object penetration was 3.559 mm in Native and 2.596 mm in Warp. The trials recorded no numerical failure or solver overflow.

## Wrist and reward diagnostics

Residual magnitudes are measured relative to the corresponding reference wrist pose over the observed controls.

| Backend and wrist | Requested → issued translation P95 | Requested → issued rotation P95 |
|---|---:|---:|
| Native left | 43.87 → 45.26 mm | 21.13° → 21.72° |
| Native right | 25.70 → 25.70 mm | 28.70° → 28.70° |
| Warp left | 46.15 → 45.47 mm | 22.73° → 19.56° |
| Warp right | 25.10 → 25.10 mm | 28.65° → 28.65° |

The right-wrist position difference between the requested and issued targets had P95 of 26.81 mm in Native and 27.70 mm in Warp. This vector gap reflects changes in target direction and magnitude. By the third command, the left issued wrist target was 35.3 mm farther from the reference object center than the reference wrist was. Every trial recorded zero positive left-hand normal force during the observed controls.

| Mean cost per control | Native | Warp |
|---|---:|---:|
| Wrist residual | 0.01134 | 0.01093 |
| Action rate | 0.00263 | 0.00252 |
| Action acceleration | 0.00313 | 0.00293 |
| Graded penetration | 0.01094 | 0.00332 |

The static wrist residual term was 3.29% of the weighted positive tracking reward in Native and 2.94% in Warp. The next matched test should isolate an increase in the static wrist residual weight from 0.012 to 0.018. The first-second results and left-hand contact establishment provide early diagnostics. The current traces cover at most 0.36 s, so the value of large residuals later in the trajectory remains unmeasured.

![Requested and issued wrist residuals and object tracking during the observed opening](evidence/wrist_residual_and_tracking.png)

## Provenance and evidence

- Reference source `remote_control_0820_full_surface_20261206/dual_verified/reference.npz` with SHA-256 `719b0a42b622a62b3b51672f5a71d7e495a1f7761c341aa1ffd24bdea70b1d18`.
- Run-specific source revision `b1df6254e7606569c802b2d7aea1ecd1b0ec4cb8`, based on `f2b709bb04bd420915a264db8ffa22929c5fda30`. The run-specific patch bound the exact reference and added physical reward telemetry.
- Actor export `checkpoint_06000.actor.pt` with SHA-256 `961a3cfef3165c4c4a59ef049ac985cf6155274ace3e6b4bc223cad10f98fa4a`. The [training summary](evidence/training_summary.json) and [checkpoint pointer](evidence/latest_checkpoint.json) identify the Ubuntu archive containing the checkpoint and ten original traces.
- [Training manifest](evidence/manifest.json), [milestone ledger](evidence/training_milestones.json), and [initial-state qualification](evidence/qualification_summary.json).
- [All ten trial receipts](evidence/nominal_evaluation.json), [per-trial CSV](evidence/trials.csv), and [wrist and reward diagnostics](evidence/wrist_reward_diagnostics.json).
- [Evidence checksums](evidence/SHA256SUMS).
