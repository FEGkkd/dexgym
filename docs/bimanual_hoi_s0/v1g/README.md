# V1-G single-actor Remote Controller tracking

V1-G uses one reference-conditioned Actor for every control interval and every training world. A fresh run initializes its Actor, Critic, D0 world model, observation statistics and physical Replay. Reference-state initialization and adaptive reset sampling use the same physical control and the same Actor throughout the episode. Exact resume restores the state of that V1-G run.

[Round 3 fixed evaluation, feasibility audit and pilot reports](round3/README.md).

## Policy and control

| Setting | Value |
|---|---|
| Actor | 745 → 1024 → 512 → 256 → 52, ELU hidden activations, Tanh output |
| Trainable Actor parameters | 1,433,396 |
| Input normalization and Actor learning rate | One RunningNorm, 0.0001 |
| Hand residual | ±0.25 rad |
| Wrist residual limits per hand | 25 mm translation norm, 15-degree rotation norm |
| Wrist speed limits | 0.75 m/s and 8 rad/s |
| Wrist acceleration limits | 40 m/s² and 260 rad/s² |
| Physical environment | Two Wuji hands, a free Remote Controller with 165 convex colliders, 1g |
| Control and solver frequency | 50 Hz and 500 Hz |
| Reference | Solver-compatible `remote_control_0820_take01`, 1,233 states and 1,232 controls |

Fresh V1-G runs use these residual bounds. Exact resume and evaluation read the bounds from the run or actor manifest;
the published 6,000- and 10,000-update runs used 60 mm and 1 rad. Action regularization uses the physical residual represented in the previous action units so an equivalent requested movement receives the same regularization scale. Exploration is scaled per channel to preserve its nominal physical magnitude. The D0 world model and Critic keep their established backbone sizes.

## Reward and termination

The fixed reward combines 65% object tracking and 35% hand tracking with action regularization. Object position, orientation, linear velocity and angular velocity contribute 35%, 45%, 10% and 10% within the object term. Hand tracking keeps the joint, keypoint, wrist and hand–object relative pose terms.

The current training reward uses tracking and action regularization. At 50 Hz we record the worst hand-object, same-hand and cross-hand depth across all ten solved substeps. Penetration is a physical diagnostic and an independent evaluation criterion. Both physical and imagined rewards omit the graded depth penalty, so the Actor's imagined rollout skips the collision query. Historical reward configurations retain their graded costs and can be used to evaluate the corresponding saved Actor.

Tracking failure uses 100 mm position error or 90 degrees orientation error sustained for ten intervals. Drop, infeasible commands and numerical or solver failure retain their existing handling. The reference endpoint and time limit keep their existing end and truncation semantics. Historical Actor manifests retain their training termination rules. Evaluations record the active termination config separately. An old replay contains terminal transitions from the earlier rules and belongs to its original experiment.

The checked-in solver-compatible reference has SHA-256 `f5b0689a9a08c625c4edcfe81f972209cd694d0d0563ca36fdcc3e8579e89529`. Its separate Native and Warp RSI qualification accompanies it in `data/hoi/processed/remote_control_0820_take01/`.

## Acceptance protocol

Each backend runs five fresh frame-zero episodes from the same nominal state. Completion requires all 1,232 control intervals, one initialization, no drops and finite physics. The independent quality check still flags a hand-object peak above 5 mm or three consecutive control peaks above 3 mm, even when the episode completes. Each episode must satisfy position and orientation RMSE of at most 15 mm and 15°, and P95 of at most 30 mm and 30°. Performance on the preselected legal first-frame perturbations is reported separately. Object and wrist speed, acceleration and jerk, as well as action and command changes, are recorded separately from the phase-one pass gate.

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

## Verified implementation on 2026-12-06

- The full bimanual task suite reported 223 passed and one skipped.
- The RTX 5090 ran the fresh 16-world smoke, restored the exact iteration-one checkpoint and executed a joint update. This produced 1 Actor update, 20 Critic updates and 10 world-model updates across the two iterations. The Actor's parameter L2 change after the joint iteration was 0.1161.
- A separate 4,096-world Warp collection advanced four intervals per world at 1g. It solved 16,384 control intervals with zero numerical failures and zero contact buffer overflows. The highest sampled hand–object penetration was 1.233 mm in this check.
- Actor-only playback completed the 12-control integration check in both Native and Warp. Each backend measured 120 solver calls and one initialization.
- The independent full evaluator attempted all five nominal episodes and initialized all 12 additional perturbations per backend using the marked smoke weights. The smoke Actor scored 0/5 on each set of nominal episodes. Formal training and the trained-policy 5/5 acceptance remain pending.

The [verification summary](evidence/seed49/verification.json), [training ledger](evidence/seed49/training_metrics.jsonl), [short replay](evidence/seed49/short_physical_replay.json), and [individual full-protocol trials](evidence/seed49/full_protocol_probe.json) cover the verified implementation. The [4,096-world check](evidence/seed49/validate_4096.py) accepts the output directory of the two-iteration smoke run.

## Full-surface reference experiment

- [Seed 49 at 6,000 updates and ten 1g physical evaluations](full_surface_seed49_06000/README.md)
- [Seed 49 at 10,000 updates with wrist residual weight 0.018](full_surface_seed49_10000_r018/README.md)
- [25 mm / 15 degree seed 49 campaign pause and best 1g evaluation](wrist25_seed49_paused/README.md)

## Training performance audit

See [the Uni-SuperMimic comparison](performance_audit.md) for the measured
baseline, isolated GPU probes and the exact task settings used in this audit.

The [zero-residual and learning study](next_steps/README.md) records staged work and its evidence.
