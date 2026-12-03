# P2 independent verdict

**Overall: PARTIAL — local learned improvement. D6: TRAINING_EXECUTED / POLICY_NOT_QUALIFIED. D7: FAIL — POLICY_NOT_QUALIFIED.** The evidence does not support full-motion PASS. No critical evidence inconsistency was found.

This review independently executed `review_p2_evidence.py` against the official policy trace, both full independent traces, training logs, window reports, and video. It did not launch a new policy rollout. The actual independent Native rollout used the reviewer's unchanged script: its SHA256 matches `b5328a0e365b35acad2ab74e6cb316567d70ecf814163d318777b71a2865cac2`. All 34 recorded runtime source hashes match the local source after Windows line-ending normalization. Product source was not edited by this review.

## Recomputed result

| Quantity | Independently verified result |
|---|---:|
| Checkpoint update / total transitions | 200 / 1,638,400 |
| Frame-zero task-terminal coverage | 137 / 1,232 = 11.1201% |
| Task-terminal physical duration | 2.74 s at 1g |
| Position RMSE / P95, observed 137 intervals | 12.2223 / 28.3719 mm |
| Rotation RMSE / P95, observed 137 intervals | 67.6004 / 97.4467° |
| First task failure | Frame 137: ten consecutive orientation errors above 90° |
| Independent continuation first drop | Frame 178 |
| Audited solver calls per full independent rollout | 12,320 |
| Mid-episode resets / object-write audit failures | 0 / 0 |

The first 137 independent policy poses match the official physical trajectory exactly. Recomputed official errors differ from the receipt by at most 1.42e-14; recomputed full independent errors match exactly. The full independent continuation has all 1,232 intervals and the expected 24.64 s clock. This is an audit continuation after task failure, not successful completion. Its large post-drop full-timeline errors and FAIL status are retained.

Both zero and policy independent runs audit raw object qpos, qvel, time, external wrench and generalized force at every actual solver boundary. The code identity and actual receipts support the reported absence of object writes and force assistance outside the solver. The zero baseline fails/drops at frame 23. This is Native CPU replay evidence; the CUDA training and D4 evidence are separate.

## Comparisons and denominators

- The P2 150-step and 400-step suites each attempted all six requested windows, skipped none, and completed **0/6**. Both tracking-success counts are also **0/6**, and both promotion flags are false. The reported mean matched-window improvements, 12.8650 mm / 1.4223° and 8.3549 mm / 3.7235°, recompute correctly. Several individual windows regress; the means do not establish uniform improvement.
- The official frame-zero zero/policy comparison uses the same **23 matched intervals**. Independent raw-trace recomputation confirms position/rotation RMSE improvements of **66.4982 mm / 35.9699°**. Comparing the zero's 23-step RMSE directly to the policy's 137-step RMSE would use different denominators and should be avoided.
- P1 supplies limited short-window learning evidence: five of six 50-step windows complete for both zero and policy, with two policy tracking passes versus one zero pass. Together with the extended P2 frame-zero execution, this supports a qualified statement of local improvement, not broad convergence.
- Suppressing wrist residuals reduces terminal coverage from 137 to 40 steps; suppressing finger residuals reduces it to 56. Both action groups contribute in this tested rollout. This does not establish full-motion coordination.
- The legal −3 mm translation and −3° rotation initial perturbations reach 138 and 134 policy steps versus 22 and 26 zero steps. Initial actions change under the same reference goal. Both perturbed policies still fail sustained rotation tracking, so these are closed-loop response diagnostics, not successful full recovery.

## Video and performance interpretation

The actual synchronized MP4 hash matches the receipt. Independent MP4-container inspection confirms **1,232 frames and 24.64 seconds**. That is the scheduled comparison length; the official physical policy contributes only 137 observed control intervals. Renderer source labels later frames as unobserved and holds the last physical state. The frame-zero 12.22 mm position RMSE must always be labeled as a 137-interval statistic; neither it nor total accumulated rotation makes the failed orientation trajectory qualified.

P1 and P2 contain 100 actual update records each, contiguous updates 1–200, finite numeric metrics, nonzero actor/critic changes, and zero logged solver overflow/numerical-failure fractions. Their GPU time totals approximately 0.26553 hours. These establish training execution. They do not change the failed task qualification.

Raw machine-readable audit: `p2_evidence_review.json`. Reproduction command:

```text
python artifacts/bimanual_hoi_s0/v1d/independent_review/review_p2_evidence.py
```

The pending seed-113 replication is not included in this P2 verdict.
