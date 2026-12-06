# Remote Controller SuperMimic continuation

Experiment completed on 2026-12-06. Seed 49 resumed from the historical 40,000-update checkpoint and executed 30,000 new actor updates in fifteen 2,000-update stages. Each stage was reviewed in 1g physical simulation. Rejected trials counted toward the training budget and resumed from the previous retained state, including its replay. The retained checkpoint labels are model-lineage iterations.

The task uses two floating Wuji Hand 2.2 hands, the corrected original 165-part convex Remote Controller collision model and the solver-compatible `remote_control_0820_take01` reference. The reference has 1,233 states and 1,232 controls at 50 Hz. The physics solver runs at 500 Hz. The run used 4,096 training environments, 745 observation dimensions and 52 action dimensions. Reference SHA-256 `f5b0689a9a08c625c4edcfe81f972209cd694d0d0563ca36fdcc3e8579e89529`.

## Physical replay at 1g

| Policy and solver | Controls | Duration | Position RMSE | Rotation RMSE | Peak hand-object penetration |
|---|---:|---:|---:|---:|---:|
| Historical 40k, Native | 987 / 1,232 | 19.74 s | 10.79 mm | 21.97° | 2.89 mm |
| Retained recovery point 44k, Native | 1,225 / 1,232 | 24.50 s | 8.60 mm | 28.20° | 2.77 mm |
| Full-execution candidate 46k, Native | 1,232 / 1,232 | 24.64 s | 19.05 mm | 16.40° | 3.38 mm |
| Same 46k, successful Warp repeat | 1,232 / 1,232 | 24.64 s | 12.35 mm | 15.59° | 2.73 mm |

The 46k candidate completed a free-object episode in both solvers. Its three Warp trials completed 179, 332 and 1,232 controls. The successful replays missed the precision gate. The 44k policy remains the recovery point. It improved Native position tracking and stopped with an orientation error seven controls from the end. Both policy checkpoints and their matched replay files are retained on the training host. Their paths and SHA-256 digests are recorded in the [44k manifest](evidence/selected_checkpoint.json) and [46k manifest](evidence/complete_policy/checkpoint_info.json).

## Graded penetration

The physical criterion uses peak hand-object penetration across the ten 2 ms substeps in each 20 ms control interval.

| Penetration depth | Response |
|---|---|
| Up to 2 mm | Zero additional penalty |
| Above 2 and up to 3 mm | Linear increase to 0.03 |
| Above 3 and up to 5 mm | Linear increase to 0.15. Termination after three consecutive control intervals above 3 mm |
| Above 5 mm | Termination in the same control interval |

For the same 46k actor and Native initial state, the graded and strict 3 mm replays had identical commands and object poses for the first 1,163 controls. The strict replay stopped at 23.26 s with 3.332 mm of peak penetration. The graded replay executed the remaining 69 controls without a drop or reset. This comparison isolates the termination rule for this rollout. The imagination model uses predicted endpoint geometry for its penetration approximation.

## Evidence and training cost

The campaign attempted 245,760,000 physical controls, of which 245,759,998 were valid, and executed 2,457,600,000 solver substeps. Fresh-label warmup added 1,310,720 physical controls, accounted for separately. Measured training time summed across update logs was 19,342.89 s (5.37 h).

- [Campaign summary and fifteen evaluation stages](evidence/campaign_result.json)
- [Evaluation decisions and reward revisions](evidence/decisions/)
- [Per-stage compressed training logs](evidence/training_logs/)
- [46k Native video](evidence/complete_policy/native_full_episode.mp4) and [Native metrics](evidence/complete_policy/native_evaluation.json)
- [46k Warp video](evidence/complete_policy/warp_full_episode.mp4), [successful Warp metrics](evidence/complete_policy/warp_evaluation.json) and [all Warp trial reports](evidence/complete_policy/warp_repeats/)
- [46k strict 3 mm metrics](evidence/complete_policy/native_strict_3mm_evaluation.json)
- [44k Native video](evidence/selected/full_episode.mp4) and [Native metrics](evidence/selected/evaluation.json)
- [Evidence SHA-256 manifest](evidence/SHA256SUMS)
