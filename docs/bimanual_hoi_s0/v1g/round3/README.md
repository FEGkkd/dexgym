# Remote Controller S0 Round 3

Run root on Ubuntu: `/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/v1g_round3_seed49/`.

## Step 0  Fixed-distribution evaluation

**PASS.** The full E2b 6000 evaluation took 284.03 s on the Ubuntu host. The paired runs use the same 165-piece scene, 1g, starts, object perturbations and termination. Each return is divided by the full 200 controls, with a zero-valued tail after termination.

| Backend | Policy | Nominal controls, median | Nominal population SD | Nominal + 12 median | Fixed return/control | Mean absolute H8 gap/control |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Native | Zero | 139 | 0 | 149 | 0.345193 | 0.114543 |
| Native | E2b 6000 | 181 | 0 | 127 | 0.170440 | 0.107170 |
| Warp | Zero | 139 | 0 | 139 | 0.338448 | 0.115620 |
| Warp | E2b 6000 | 168 | 39.961982 | 139 | 0.168659 | 0.099731 |

Native nominal traces are byte-identical across the reproducibility repeat for each policy. They contribute one outcome each to the survival statistic. Warp E2b nominal executions reached 168, 193, 111, 199 and 105 controls. The mean signed E2b H8 reward gap was +0.101990 Native and +0.091487 Warp. E2b's apparent nominal survival gain did not persist in the fixed-distribution return or the perturbed survival result.

- [Acceptance and hashes](evidence/eval_v2_summary.json)
- [Paired zero-residual floor](evidence/zero_residual_floor_v2.json)
- [All evaluation metrics](evidence/e2b_06000_eval_v2.json)

The command was run from the Ubuntu worktree with the V1-G 6000 actor-only and dynamics checkpoints.

```bash
run=/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/v1g_round3_seed49
e2b=/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/v1g_next_steps_seed49/E2B/checkpoint_06000
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.eval_v2 \
  --actor "$e2b.actor.pt" --checkpoint "$e2b.pt" \
  --reference "$run/inputs/reference.npz" --qualification "$run/inputs/rsi_qualification.json" \
  --output "$run/eval"
```

## Step 1 — Reference feasibility

The 165-part remote audit evaluated all 1233 states and 27 strictly open-loop zero-residual starts at each gravity. Nine of the eleven historical intervals had contact proximity with nearby sustained orientation error in 0g. The intervals at 163 and 795 remain unresolved. Neither the paired gravity comparisons nor the landmark distances establish a camera pose error or a loss of contact in retargeting. The training mask covers 166 evidence-backed frames; the two unresolved intervals are excluded. The independent 641-state Cube1 clip ran in 20.14 s.

Frames 108-132 have 8-10 robot hand regions within 2 mm and a maximum kinematic overlap of about 1.71 mm. The native 1g start-0 zero replay recorded loaded contact at 25/25 controls on the left and 22/25 on the right. Peak regional normal forces were 0.607 and 0.447 N. For the starts at 0, 40 and 80, the 1g sustained orientation errors began at 131, 130 and 130. Surface proximity and measured normal load alone do not establish sufficient torque or identify an observation error. Over frames 108-132, the zero-residual runs starting at 40 and 80 traveled 96.69 and 96.75 degrees of rotational path, close to the 93.95-degree reference path. Their net rotation axes had cosines of -0.882 and -0.608 with the reference, with only 34.59 and 37.47 degrees of net rotation. This establishes an operational direction mismatch with contact present. [Measured spin response](evidence/initial_spin_response.json).

A [follow-up on the two uncertain intervals](evidence/unresolved_wall_followup.json) explains the difference. At frame 163 the historical 1g start at 120 failed near 162/163 in both engines, followed by a drop about four controls later. Two targeted Native 0g starts failed near 177/182, while their 1g counterparts avoided an early orientation failure. The case depends on the incoming state. Frame 795 was logged only by Warp after the object had already dropped at 685. Targeted starts near 795 did not reproduce an independent wall. The original 166-frame training mask is still the frozen input to all E3 variants.

- [Wall summary and runtime](evidence/wall_audit_summary.json)
- [Frames 108-132 plot](evidence/frames_108_132.png)
- [Per-reference-state audit mask](evidence/infeasible_mask.npz)

The complete per-frame report and raw 1g/0g rollouts remain under the Ubuntu run root.

```bash
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.reference.feasibility_audit \
  --reference "$run/inputs/reference.npz" --output "$run/audit_with_sweeps"
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.reference.feasibility_audit \
  --cube1-library --reference /home/ubuntu/hoi_ws/hoi_mocap/outputs/reference_trajectory_library --output "$run/audit_cube1"
```

## Step 2 — E3 pilot

E3a began from scratch with seed 49 and 4096 Warp worlds. Only the training orientation limit uses the audit-derived cursor schedule. Position and drop rules stay fixed. Both v2 evaluation backends use the same unmodified 1g termination and R0 reward used to measure E2b. Training uses the current fused contact reducer; the archived E2b used the original reducer with the same collision scene and solver. The E3 variants keep the reducer fixed across their comparisons.

The E3a integration passed 35 regressions, a real 16-world optimization smoke, and a paired 1-window Native/Warp evaluation of the smoke checkpoint. Its run manifest, logs and recursive checkpoint files are under the Ubuntu run root in `E3A`.

E3b's contact reward has been prepared for the next ordered variant if E3a misses the gate. The 0.1 contact term averages only the human-supported fingertip and palm regions on strict audited frames. The angular-velocity subweight rises to 0.20 while the remaining object subweights are proportionally normalized to 0.80 in those frames. It uses the same surface-distance differentiable geometry in physical reward and imagination. The [Native reward parity probe](evidence/e3b_reward_parity.json) compares the values at measured physics states.

At [1,000 updates](evidence/e3a_01000.json), E3a beat or tied the frozen survival floor in 11/26 Native and 14/26 Warp windows. The perturbed cohort medians gained 9 and 18 controls respectively. Fixed return was 0.239/0.241 versus 0.345/0.338 for the zero floor. Native nominal survival was 131 (one guard miss). The same-run Warp zero repeats had noticeable spread, so their individual values are retained alongside the frozen floor. A missing dependency overlay in the original evaluation launch was corrected; exact checkpoint restore replayed the pending evaluation with zero lost training updates.

The ordered pilot launcher waits for E3a and starts a later variant only after a valid rejection of its predecessor. The checkpoint guard verifies the full prior package and its paired receipt, archives rejected lineage and permits a 500-update WM-only recovery once per trusted anchor. E3d needs measured saturation above 10% in the completed E3c fixed-window assessment.

E3c uses a bounded object PD wrench exclusively in training on the audited frames. Its gain falls linearly to zero by update 4,000. Replay stores each executed wrench before normalization and D0 uses those six physical values as context. The evaluation arm uses no assistance. In the [Warp physical probe](evidence/e3c_wrench_parity.json), the pulse changed the physical response above same-state repeat noise, cleared at the end of the control interval, and stayed zero outside the mask or with zero gain. The [16-world integration smoke](evidence/e3c_cuda_smoke.json) completed 10 WM, 1 Actor and 20 Critic updates after replacing CUDA Graph-incompatible landmark indexing with device-local slicing. These are integration results; E3c has no 6,000-update policy result yet.

At [2,000 updates](evidence/e3a_02000.json), the nominal Native run reached 163 controls and passed the guard. Fixed-window return fell to 0.210 Native and 0.200 Warp. P95 penetration rose to 10.43 and 10.54 mm. The cohort medians rose to 163 and 173 controls but 5 Warp nominal trials ranged from 53 to 209 controls. This is still below the joint acceptance criteria.

At [3,000 updates](evidence/e3a_03000.json), Native nominal survival rose to 218 controls, but the Native/Warp cohort medians fell to 135/139. The fixed-window return fell to 0.199/0.196. Penetration P95 was 10.09/10.24 mm, with 12 of 26 windows meeting the survival floor on each backend. The Native nominal guard passed; full qualification still requires the registered 6,000-update comparison.

At [4,000 updates](evidence/e3a_04000.json), the Native/Warp cohort medians were 173/167 controls with only 8/26 and 11/26 windows meeting the frozen floor. The normalized P95 requested wrist translation reached the configured limit and 7.76% / 7.11% of wrist translation requests saturated. The physical penetration P95 was 11.22/10.30 mm.

The E3c small-batch checkpoint also [restored the exact assisted replay](evidence/e3c_smoke_resume.json) with no rerun updates.

An [offline E3b reward check](evidence/e3b_rescore_e3a_04000.json) rescored the aligned real E3a and zero-residual traces from 4,000 updates. The mean E3a contact bonus within the audited mask was about 0.010-0.011 per executed control. The angular reweighting reduced the E3a scores by 0.0017/0.0039 there, and raised the matching zero-residual scores by about 0.012. The frozen-R0 comparison remains the training gate. Offline rescoring does not establish a policy improvement.

At [5,000 updates](evidence/e3a_05000.json), Native nominal survival fell to 101 from 199, and the paired cohort medians fell to 115/111 controls. Fixed-window return moved up to 0.232/0.191 and remained below the zero floors. The interim protection record marked one consecutive miss and retained the 4,000-update recovery package.

The [same-issued-command diagnosis](evidence/e3a_04000_wm_same_command.json) used the 4,000-update model on the same 26 Native replay starts. Reconstructed actuator commands matched the logs exactly. At H8 the World Model had 24.51 mm position and 38.01 degrees rotation P95 error. The mean object-track score bias was +0.082 while the hand-track score bias was +0.009. The discrepancy therefore persists with the control decoder held fixed and is larger on the object side. The fixed-input probe establishes score optimism, with policy exploitation still a separate causal question.

**E3a final verdict FAIL.** [At 6,000 updates](evidence/e3a_06000.json), both backends passed the frozen survival floor in only 3/26 windows. The paired medians were 105/131 against 149/139. Fixed returns were 0.102/0.084 and penetration P95 was 11.30/10.99 mm. All seven recorded gate checks failed on both backends. The Native nominal run still reached 154 controls, which is why the nominal protection rule did not stop the pilot. [Training accounting](evidence/e3a_training_accounting.json) records 49,152,000 physical control intervals plus 262,144 prefill intervals, 30,000 WM updates, 5,500 Actor updates and 110,000 Critic updates. Numerical failures and solver overflows were zero.

The earlier retention rule kept the latest nominal guard pass and pruned E3a 4,000 even though 4,000 was stronger than 6,000 on the paired criteria. The raw 4,000 trajectories and diagnostic reports remain archived. The updated rule preserves the current recovery package and the best physically ranked guard-passing package. It ranks paired window coverage, the worst-backend cohort gain, and the worst-backend fixed-return ratio, with a formal pass first.

## Step 3 — Local reference counterfactual precheck

**Blocked on source evidence and the unchanged tail.** The audit finds real loaded contacts in frames 108-132 and supports no conclusion of pose-estimation error or lost retarget contact. A pose-only edit in those frames would leave the same initial object state and the same zero-residual control sequence for all three starts. In open-loop replay, the pose target has no object actuation. On all three real trajectories, the unchanged frames 133-142 already contain a full 10-control run over 90 degrees. These runs therefore survive any edit limited to the object target at frames 108-132. No reference or RSI was replaced and no E4 policy verdict is inferred from this precheck.

[Native tail errors for starts 0, 40 and 80](evidence/e4_data_gate.json).

A [pose-only SLERP counterfactual](evidence/e4_pose_only_probe.json) kept the actual solved trajectory byte-identical for all three starts. It reached 6.40 mm of geometry overlap and left starts 0, 40 and 80 in sustained orientation failure before frame 200. The original object target moves 91.87 degrees between the ends of the window. The probe script and raw replay arrays remain in the Ubuntu run root.

## Step 2 — E3 pilot

E3a began from scratch with seed 49 and 4096 Warp worlds. Only the training orientation limit uses the audit-derived cursor schedule. Position and drop rules stay fixed. Both v2 evaluation backends use the same unmodified 1g termination and R0 reward used to measure E2b. Training uses the current fused contact reducer; the archived E2b used the original reducer with the same collision scene and solver. The E3 variants keep the reducer fixed across their comparisons.

The E3a integration passed 35 regressions, a real 16-world optimization smoke, and a paired 1-window Native/Warp evaluation of the smoke checkpoint. Its run manifest, logs and recursive checkpoint files are under the Ubuntu run root in `E3A`.

E3b's contact reward has been prepared for the next ordered variant if E3a misses the gate. The 0.1 contact term averages only the human-supported fingertip and palm regions on strict audited frames. The angular-velocity subweight rises to 0.20 while the remaining object subweights are proportionally normalized to 0.80 in those frames. It uses the same surface-distance differentiable geometry in physical reward and imagination. The [Native reward parity probe](evidence/e3b_reward_parity.json) compares the values at measured physics states.

At [1,000 updates](evidence/e3a_01000.json), E3a beat or tied the frozen survival floor in 11/26 Native and 14/26 Warp windows. The perturbed cohort medians gained 9 and 18 controls respectively. Fixed return was 0.239/0.241 versus 0.345/0.338 for the zero floor. Native nominal survival was 131 (one guard miss). The same-run Warp zero repeats had noticeable spread, so their individual values are retained alongside the frozen floor. A missing dependency overlay in the original evaluation launch was corrected; exact checkpoint restore replayed the pending evaluation with zero lost training updates.

The ordered pilot launcher waits for E3a and starts a later variant only after a valid rejection of its predecessor. The checkpoint guard verifies the full prior package and its paired receipt, archives rejected lineage and permits a 500-update WM-only recovery once per trusted anchor. E3d needs measured saturation above 10% in the completed E3c fixed-window assessment.

E3c uses a bounded object PD wrench exclusively in training on the audited frames. Its gain falls linearly to zero by update 4,000. Replay stores each executed wrench before normalization and D0 uses those six physical values as context. The evaluation arm uses no assistance. In the [Warp physical probe](evidence/e3c_wrench_parity.json), the pulse changed the physical response above same-state repeat noise, cleared at the end of the control interval, and stayed zero outside the mask or with zero gain. The [16-world integration smoke](evidence/e3c_cuda_smoke.json) completed 10 WM, 1 Actor and 20 Critic updates after replacing CUDA Graph-incompatible landmark indexing with device-local slicing. These are integration results; E3c has no 6,000-update policy result yet.

## Step 5 — Full-task acceptance tooling

The long-run entry requires a 6,000-update pilot with both paired backend gates passed on the selected reference. It schedules evaluation every 3,000 updates and a dedicated 10,000-update gravity-course decision on the initial 1g run. The final checker uses each real trace for completion, solver health, physical penetration and action saturation. On the [2,000-update negative control](evidence/long_gate_negative_control_02000.json), it rejected both backends with zero complete qualified traces. The launch test also rejected a request without a qualified pilot, before creating a training manifest.

## User-requested pause on 2026-12-08

Training and the pilot supervisor are stopped. E3b saved its exact learner, Actor and Replay at update **599**. All three hashes matched the checkpoint pointer. The verified package, training logs and raw replay remain under the Ubuntu run root. The pending restart command was rejected by automatic review after the pause request, and no restart was executed.

E3b performed 2,995 WM, 99 Actor and 1,980 Critic updates. Its last 100 WM-only updates had a median of 0.468 s per update. The 99 joint updates had a median of 0.594 s per update, excluding checkpoint and evaluation overhead. Its first formal paired assessment at update 1,000 remains pending.

- [Pause verification and artifact hashes](evidence/user_pause.json)
- [E3a final paired result](evidence/e3a_06000.json)
- [E3a measured physical and optimization cost](evidence/e3a_training_accounting.json)
- [E4 pose-only counterfactual and measured failure](evidence/e4_pose_only_probe.json)
