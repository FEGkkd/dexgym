# Final decision and accounting

The paired zero-residual floor was 139 controls in Native and Warp.
The four registered scratch experiments were completed through their
formal gate or stop-and-repair protocol. No variant qualified.

| Study | Terminal update | Latest paired update | Native median | Warp median | Result |
|---|---:|---:|---:|---:|---|
| E1 | 3,000 | 3,000 | 21 | 22 | FAIL |
| E2a | 5,500 | 5,000 | 85 | 90 | FAIL |
| E2b | 6,000 | 6,000 | 181 | 139 | FAIL |
| E2c | 6,000 | 6,000 | 164 | 86 | FAIL |

There were 222,232,576 real training
transitions across the retained and abandoned lineages plus prefill.
The figure excludes independent evaluation and diagnosis. Each run's
cost file reports this breakdown and its actual counted solver substeps.

The strongest evidence for the short initial wrist failure is the paired
E1 ablation at update 2,000. The baseline issued only two commands, and
removing just the left rotation residual allowed all 16 diagnostic controls.
This result is confined to that checkpoint and initial state. Later stages
had additional orientation-tracking and drop failures.

No variant met the simultaneous return, contact, cross-backend survival,
wrist and imagination-gap rules. Long training and the accelerated-physics
study await a qualifying learning configuration. The independent
1g baseline, original and recovered metric streams, raw rollout artifacts
and source manifests have been retained in the Ubuntu experiment folder.

[Machine-readable study summary](evidence/summary.json)

At the 6,000-update decision, the E2b and E2c training rewards were
0.41872 and 0.41814 against the same 0.43706 lower limit. Their
imagined return exceeded physical training return by 0.07430 and
0.07118 per control, against an absolute limit of 0.05. Contact
participation passed in both cases. Both failed the wrist gate.
For E2c, the maximum per-trial left translation P95 reached the
25 mm bound in both physical backends. Its maximal nominal trial
saturation fractions were 12.5% (Native) and 18.9% (Warp).

Final regression verification passed 48 tests on the Ubuntu runtime.
[Regression result](evidence/final_regression.txt)
