# V1-G zero-residual and learning study

The report directory for this work is
`/home/ubuntu/dexgym/worktrees/bimanual-hoi-v1g-next-steps/docs/bimanual_hoi_s0/v1g/next_steps`.
Raw traces, learner state, console logs and the current queue status are retained
under `/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/v1g_next_steps_seed49`.
Keep the run manifest, gate decision, evidence and provenance in this Ubuntu
worktree for each stage. Push the source and small structured evidence to
`feat/bimanual-hoi-s0` after each completed stage. The full replay and solver
traces remain in the run folder.

## Stage 0

Use the same 1g, 165-collider scene and the frozen solver-compatible remote
reference in both backends. Survival comes from the 52D zero Actor action
through the actual V1-G decoder and termination, with frame zero and no
mid-episode resets. The failing solved control counts toward the observed
controls in both baseline and policy evaluation. Separately use the existing
audited direct-reference zero replay for all 26 windows beginning at
frames 0, 40, ... 1000, with 200 controls each. Those windows continue for
diagnostics independently of task failure. Hand-object depths exclude the
reset sample and are the maximum across all ten solved substeps. Keep the
legacy direct-command first-frame trace diagnostics distinct from the V1-G floor.

The first-frame pilots both observed 139 controls (2.78 s), with ten consecutive
orientation-error steps. Native's completed 5,200-control window sweep had
22 controls above 3 mm and 8 above 5 mm. The combined floor is published
only after Warp completes the corresponding sweep.

## E1 and E2 registration

E1 is scratch training, seed 49, 4096 worlds, 6000 updates, 500 WM-only updates,
and the 25 mm / 15 degree wrists. The current 165-part scene and action,
observation, reward weights, reset and 1g physical settings are frozen.
Depth only contributes to measurements, with depth termination disabled and
both penetration costs zero. Keep FP32, the current CPU replay and the
original contact reduction on the comparison path.

Use five nominal first-frame rollouts per backend every 1000 updates. For
the recovery guard, also run one Native nominal rollout at multiples of
500 starting at 2000. Three consecutive values below the zero-residual floor
stop policy updates. If an earlier qualifying checkpoint exists, the
supervisor restores its learner, optimiser and replay and runs up to 500
WM-only updates before the one recovery attempt. If no checkpoint qualifies,
record the failure and retain the stage as a comparison. The active checkpoint
and most recent trusted rollback package are retained, with evaluation reports
and metrics kept across stages.

Use the 200 latest training rows ending at 2000, 4000 and 6000 for return,
contact and reward-gap checks. Both medians must exceed their own zero-residual
floor for selection. The at-least-floor test is also recorded by itself.
For wrist limits, use the left requested-wrist P95 and the pooled two-wrist
requested translation saturation in each nominal trial. Record issued wrist
P95 separately. Divide imagined return by the actual configured horizon,
which is 16 for E1 and 8 for the E2 experiments.

Only run E2 after an E1 failure. Start each variant from zero and retain its
own exact resume identity under Task-V1-H.

| Variant | Changes from preceding configuration |
|---|---|
| E2a | H8 imagination and 0.30 bootstrap weight |
| E2b | Finger exploration 0.06 rad, wrist translation 5 mm and rotation 3 degrees per axis |
| E2c | L2 on active normalized residual action, scheduled from 1.0 to 0.1 over the first 3000 Actor updates |

## Long-run and acceleration gates

The first qualifying configuration is selected for a fresh long run.
At 10,000 updates compare frame-zero survival with 300 controls. If below
the threshold, record the curriculum trigger and preserve the checkpoint
and run evidence. The conditional gravity-ramp implementation has passed the Warp restart
smoke. It requires a new from-scratch experiment when activated. The historical 146c1b5 change was a
PPO ramp over 1200 updates; it does not establish the planned SuperMimic
1500-update contract.

Use the established five Native and five Warp nominal 1g acceptance runs
and 12 perturbations after long training. Test the collision proxy, GPU
Replay and overlap sequentially only after physical learning passes.
The full FP32 GPU ring is the starting point for exact Replay parity.
Neither reduced precision nor a shorter ring can establish exact parity
with full-precision sampling from the original full ring by assumption.

## Reproduction

From the Ubuntu worktree with the existing `scripts/supermimic/host.sh` runtime,
run `supermimic.zero_floor` once with each of `--backend native` and
`--backend warp`, passing the same reference, qualification and output
directory. Keep their worker PID files and logs under the run root.
`run.py` accepts `--run-root`, `--reference` and `--qualification`; it aggregates
and publishes the floor, waits for 4096-world GPU memory, and runs the staged
comparisons with reproducible arguments in their Ubuntu log files.

## Report index

- [Stage 0 results and E1 launch](01_floor_and_e1_launch.md)
- [E1 first checkpoint and exact restore](02_e1_first_checkpoint.md)
- [E1 wrist diagnostic](03_e1_02000_wrist_diagnostic.md)
- [E1 guard rollback and WM-only repair](04_e1_guard_and_repair.md)
- [E1 decision and E2a launch](05_e1_decision_e2a.md)
- [Conditional gravity ramp readiness](06_conditional_gravity_readiness.md)
- [E2a first nominal checkpoint](07_e2a_first_checkpoint.md)
- [E2a at 2,000 updates](08_e2a_02000.md)
- [E2a guard rollback and repair](09_e2a_guard_and_repair.md)
- [E2a decision and E2b launch](10_e2a_decision_e2b.md)
- [E2b first nominal checkpoint](11_e2b_first_checkpoint.md)
- [E2b at 2,000 updates](12_e2b_02000.md)
- [E2b at 3,000 updates](13_e2b_03000.md)
- [E2b at 4,000 updates](14_e2b_04000.md)
- [E2b first 6,000-update gate and rollback](15_e2b_first_gate.md)
- [E2b decision and E2c launch](16_e2b_decision_e2c.md)
- [E2c first nominal checkpoint](17_e2c_first_checkpoint.md)
- [E2c at 2,000 updates](18_e2c_02000.md)
- [E2c intermediate physical results](19_e2c_midpoints.md)
- [E2c first guard and selected recovery point](20_e2c_guard.md)
- [E2c verified repair and second 5,000-update replay](21_e2c_repair.md)
- [Final decision and accounting](22_final_decision.md)
