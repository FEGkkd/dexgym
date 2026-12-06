# V1-G single-actor Remote Controller tracking

V1-G uses one reference-conditioned Actor for every control interval and every training world. A fresh run initializes its Actor, Critic, D0 world model, observation statistics and physical Replay. Reference-state initialization and adaptive reset sampling use the same physical control and the same Actor throughout the episode. Exact resume restores the state of that V1-G run.

## Policy and control

| Setting | Value |
|---|---|
| Actor | 745 → 1024 → 512 → 256 → 52, ELU hidden activations, Tanh output |
| Trainable Actor parameters | 1,433,396 |
| Input normalization and Actor learning rate | One RunningNorm, 0.0001 |
| Hand residual | ±0.25 rad |
| Wrist residual limits per hand | 60 mm translation norm, 1 rad rotation norm |
| Wrist speed limits | 0.75 m/s and 8 rad/s |
| Wrist acceleration limits | 40 m/s² and 260 rad/s² |
| Physical environment | Two Wuji hands, a free Remote Controller with 165 convex colliders, 1g |
| Control and solver frequency | 50 Hz and 500 Hz |
| Reference | Solver-compatible `remote_control_0820_take01`, 1,233 states and 1,232 controls |

The wider spatial bounds preserve the established wrist feasibility limits. Action regularization uses the physical residual represented in the previous action units so an equivalent requested movement receives the same regularization scale. Exploration is scaled per channel to preserve its nominal physical magnitude. The D0 world model and Critic keep their established backbone sizes.

## Reward and termination

The fixed reward combines 65% object tracking and 35% hand tracking with action regularization. Object position, orientation, linear velocity and angular velocity contribute 35%, 45%, 10% and 10% within the object term. Hand tracking keeps the joint, keypoint, wrist and hand–object relative pose terms.

The physical penetration rule uses the worst hand–object depth across the ten solved substeps in a control interval. Penalty is zero through 2 mm, rises linearly to 0.03 at 3 mm, and rises to 0.15 at 5 mm. Three consecutive intervals above 3 mm or any interval above 5 mm ends the episode. Pose failure uses 100 mm position error or 90° orientation error sustained for ten intervals. A drop or an invalid physical solve ends the episode. Imagination uses a differentiable geometry estimate for the graded loss and carries the corresponding persistence state. Formal evaluation uses solved contact depths.

The checked-in solver-compatible reference has SHA-256 `f5b0689a9a08c625c4edcfe81f972209cd694d0d0563ca36fdcc3e8579e89529`. Its separate Native and Warp RSI qualification accompanies it in `data/hoi/processed/remote_control_0820_take01/`.

## Acceptance protocol

Each backend runs five fresh frame-zero episodes from the same nominal state. Completion requires all 1,232 control intervals before any failure, one initialization, no drops, the graded penetration rule, and finite physics. Each episode must satisfy position and orientation RMSE of at most 15 mm and 15°, and P95 of at most 30 mm and 30°. Performance on the preselected legal first-frame perturbations is reported separately. Object and wrist speed, acceleration and jerk, as well as action and command changes, are recorded separately from the phase-one pass gate.

The independent evaluator publishes every attempted trial. Repeated nominal runs test reproducibility from the fixed start. The separate perturbation cohort tests sensitivity to different legal initial states.

## Training and verification

The training entry uses the existing online SuperMimic loop and its repeated real collection. For a bounded implementation check, start fresh and stop after the first world-model update interval, then restore the same run and execute the joint update interval.

```bash
run=artifacts/bimanual_hoi_s0/v1g_smoke
bash scripts/supermimic/host.sh \
  -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train \
  --output "$run" --smoke --stop-after 1
bash scripts/supermimic/host.sh \
  -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train \
  --output "$run" --smoke --resume --stop-after 2
```

For an independent evaluation, supply the actor-only `.actor.pt` export from the run. The default protocol runs both solvers. For integration checks, `--smoke-controls` uses a shortened physical rollout on each selected solver.

```bash
data=data/hoi/processed/remote_control_0820_take01
bash scripts/supermimic/host.sh \
  -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_evaluate \
  --actor "$V1G_ACTOR_EXPORT" \
  --reference "$data/reference_solver_compatible.npz" \
  --qualification "$data/rsi_qualification_solver_compatible.json" \
  --output artifacts/bimanual_hoi_s0/v1g_evaluation
```
