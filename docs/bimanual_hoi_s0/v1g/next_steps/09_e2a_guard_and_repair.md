# E2a guard and WM-only repair

The Native sequence after the trusted 2,000-update checkpoint was
107, 112 and 131 controls at 2,500, 3,000 and 3,500 respectively.
All three were below 139, so the guard restored the complete 2,000
checkpoint package. These are the original-attempt reports; later
checkpoints use the recovered lineage.

The 500-update recovery ended at 2,500 and performed 2,500 WM updates.
The automatic proof matched Actor and Critic parameter and running-norm
digests and their optimizer update counters. The world model digest
changed. The joint learner resumed from the repaired point.

[Original 3,500-update guard](evidence/E2A/first_attempt_03500.json)
[Automatic repair proof](evidence/E2A/02000_02500_repair.json)
