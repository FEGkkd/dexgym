# E1 survival guard and world-model repair

| First-attempt update | Native controls | Warp controls |
|---:|---:|---:|
| 1,000 | 194 | 202 |
| 2,000 | 2 | 2 |
| 2,500 | 89 | Not scheduled |
| 3,000 | 79 | 94 |

The floor was 139 controls per backend. At 3,000 the third consecutive
Native probe below the floor stopped Actor updates. The first-attempt
receipts from 2,000 through 3,000 were archived before restoring the full
1,000-update checkpoint and its Replay. The prior physical and optimizer
costs remain in the reworked ledger and resume history.

The 1,000-to-1,500 recovery collected 4,096,000 physical transitions and
executed 40,960,000 solver substeps. The world model performed 2,500 updates.
The saved Actor and Critic, including all running-normalizer entries, were
bitwise identical across the two endpoints. Their optimizer update
counters stayed at 500 and 10,000 respectively.

The normal E1 joint learner resumed from the verified 1,500 recovery
point. Its next 2,000-update evaluation will distinguish the new
training lineage from the archived first attempt.

[World-model-only checkpoint comparison](evidence/E1/01500_wm_only_repair.json)
