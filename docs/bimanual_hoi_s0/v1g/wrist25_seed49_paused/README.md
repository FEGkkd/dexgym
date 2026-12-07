# V1-G Remote Controller, wrist25 campaign pause

Seed 49 was initialized from scratch with a 4,096-world MuJoCo Warp learner. The per-wrist residual norms were 25 mm and 15 degrees. The initial wrist residual penalty was 0.012. The control contract used 1g, a 50 Hz policy, a 500 Hz solver, the existing 165-part collision scene, and the full-surface reference.

The campaign was paused at **39,025 effective updates** following the user's pause request. A total of **6,131 additional iterations** were discarded and logged after reward rollbacks. The latest recovery bundle is iteration 39,025 and the best bundle is iteration 3,000. The two bundles were checked against their saved SHA-256 digests. See the [training summary](evidence/training_summary.json) for the physical sampling counters and throughput. The learner paused with source revision c2c23c07928e0a445b20a93098c6450f3dd17f0a.

## Best Actor at 1g

The evaluation uses the single Actor saved at **3,000**. Each backend attempted five nominal rollouts from frame zero with the same Actor and normalizer. One full motion is 1,232 controls or 24.64 seconds.

| Backend | Trials | Observed controls | Observed duration | Full motion | Drops | Peak hand-object penetration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native MuJoCo | 5 | 20/1,232 | 0.40 s | 0/5 | 5/5 | 4.01 mm |
| MuJoCo Warp | 5 | 18-20/1,232 | 0.36-0.40 s | 0/5 | 5/5 | 4.86 mm |

The [comparison video](evidence/v1g_wrist25_best_1g.mp4) shows reference kinematics alongside real physical states from trial one of each backend. The sealed [trial receipts](evidence/nominal_1g_evaluation.json) give all ten results and trace hashes.

## Reward trials and rollbacks

The initial 3,000-update evaluation reached 20 controls per backend. Both alternative rewards were evaluated against that physical checkpoint.

1. The relative_position trial reached 12/10 Native/Warp controls and had 7.29/5.99 mm peak penetration. The 3,000-update checkpoint, simulator state, optimizer state, and Replay were restored.
2. The penetration trial reached 18/14 Native/Warp controls and had 3.42/3.30 mm peak penetration. The 3,000-update checkpoint, simulator state, optimizer state, and Replay were restored.

The original reward was used for the next attempt of this interval. Each subsequent milestone received a fresh physical evaluation. The scheduler opens a new single-factor trial when the current milestone also becomes the best retained checkpoint, so it can restore the full source state with the two-bundle retention policy. The later milestones retained R0.

| Effective update | Reward | Native controls | Warp controls | Next reward |
| ---: | --- | ---: | ---: | --- |
| 3,000 | R0 | 20 | 20 | relative_position |
| 6,000 | R0 | 17 | 25 | R0 |
| 9,000 | R0 | 10 | 10 | R0 |
| 12,000 | R0 | 19 | 12 | R0 |
| 15,000 | R0 | 14 | 15 | R0 |
| 18,000 | R0 | 10 | 14 | R0 |
| 21,000 | R0 | 17 | 16 | R0 |
| 24,000 | R0 | 16 | 17 | R0 |
| 27,000 | R0 | 12 | 12 | R0 |
| 30,000 | R0 | 19 | 20 | R0 |
| 33,000 | R0 | 16 | 17 | R0 |
| 36,000 | R0 | 16 | 16 | R0 |
| 39,000 | R0 | 19 | 15 | R0 |

## Evidence and reproduction

- [Initial contract and provenance](evidence/manifest.json), [milestone metrics](evidence/milestone_reviews.json), and [resume and discarded work ledger](evidence/resume_events.jsonl)
- [Latest recovery pointer](evidence/latest_checkpoint.json), [best pointer](evidence/best_checkpoint.json), and [evidence checksums](evidence/SHA256SUMS)
- [Pause evaluation and rendering entry points](tools), which operate on the archived run directory on Ubuntu

With RUN bound to the archived directory and the existing DexGym runtime configured, the 1g rollout and video can be reproduced from the command line.

~~~bash
tools=docs/bimanual_hoi_s0/v1g/wrist25_seed49_paused/tools
bash scripts/supermimic/host.sh "$tools/evaluate_paused.py" "$RUN"
bash scripts/supermimic/host.sh "$tools/render_paused.py" "$RUN"
~~~
