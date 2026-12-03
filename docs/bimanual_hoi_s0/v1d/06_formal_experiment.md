# D6 experiment protocol

Training uses only the frozen remote-control reference and its qualified starts. It issues 52 residual actions at 50 Hz to the validated scene. The remote control remains a free dynamic body under the 500 Hz solver. Final evaluation uses 1.00g.

The initial formal experiment uses seed 49, 128 worlds and 64 steps per rollout. The D4 scaling sweep measures higher-throughput large batches. This first experiment uses a smaller batch to fit alongside the Ubuntu host's active workload and to evaluate more frequently in elapsed time. Each 100-update segment consumes 819,200 transitions. The initial budget ceiling is 1,000 updates and 8,192,000 transitions across curriculum stages. Segments can end on a qualification result or pause for a documented diagnostic. Seed 113 is the second-seed replication.

| Stage | Controls | Length | Fixed evaluation starts |
| --- | ---: | ---: | --- |
| P1 | 50 | 1.00 s | 0, 50, 300, 600, 900, 1100 |
| P2 | 150 | 3.00 s | 0, 50, 300, 500, 700, 1000 |
| P3 | 400 | 8.00 s | 0, 50, 180, 350, 580, 800 |
| P4 | 1232 | 24.64 s | 0 |

An independent deterministic evaluation pairs the policy with zero residual from each of the same legal starts. Promotion requires at least 80% completion, no solver or clock fault, no abnormal wrist saturation or contact load, and improved matched tracking. At least one mean position or rotation RMSE must improve, while the other must stay within 1 mm or 1 degree of the baseline. A failed promotion triggers a documented review before extending the budget. P4 uses the full-episode qualification in the D7 protocol.

The candidate angular-velocity scale of 2 rad/s amplified differences between the two collision solvers during a single control interval. D2 measured a 3.02 rad/s P95 reference angular speed. The pose-tracking reward uses 3 rad/s, 30 mm and 20 degrees. Positive reward is 65% object tracking and 35% hand tracking. The first policy uses no explicit contact labels or contact shaping. Regional load, peak contact force, and penetration remain physical diagnostics. Existing failure checks cover abnormal penetration and solver faults.

Run IDs for the current policy use the `v1d_pose_tracking_757` checkpoint contract. The pilot with 781 observations and explicit contact shaping stopped after 17 formal updates and 139,264 transitions. Its metrics and smoke checkpoint remain historical evidence. Start the current policy with fresh weights rather than resuming those checkpoints.

```bash
V1D=artifacts/bimanual_hoi_s0/v1d
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.ppo_train \
  --qualification "$V1D/d2_final/rsi_qualification.json" --output "$V1D/d6_pose_seed49_p1_a" \
  --seed 49 --device cuda:0 --num-envs 128 --horizon 50 --gravity 1 --rollout 64 \
  --updates 100 --checkpoint-every 100
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.ppo_evaluate \
  --qualification "$V1D/d2_final/rsi_qualification.json" --checkpoint "$V1D/d6_pose_seed49_p1_a/latest.pt" \
  --output "$V1D/d6_pose_seed49_p1_a_eval" --device cpu --seed 49 --horizon 50 \
  --fixed-starts 0 50 300 600 900 1100
```
