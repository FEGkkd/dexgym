# E2b final decision and E2c launch

The repaired E2b learner reached 6,000 updates. Native survival
improved from 87 to 181 median controls relative to the initial
6,000 checkpoint. Warp improved from 94 to 139. The Native result
exceeds its zero-residual floor; the Warp result equals it.

| Final criterion | Measured decision |
|---|---|
| Training physical reward | 0.41872 against 0.43706 minimum |
| Left and right physical contact fractions | 0.76070 and 0.79471, both above their prefill |
| Nominal medians exceed both physical floors | Native 181, Warp 139; no strict improvement in Warp |
| Wrist residual and saturation | Gate failed |
| Imagined minus physical reward per control | +0.07430, above the 0.05 limit |

E2b is FAIL. Its repair was verified to leave Actor and Critic
parameters and normalization unchanged while the WM performed
2,500 updates. The following joint training produced the final trial.

Task-V1-H-E2C then began from scratch in 4096 worlds. It keeps the
E2b physical exploration amplitudes, H8 and 0.30 bootstrap, and adds
the registered Actor zero-residual L2. The coefficient is 1.0 for the
first Actor update and decreases to 0.1 by the 3,000th Actor update.
The physical reward and termination contract are the same as E2b.

[E2b final gate](evidence/E2B/study_gate.json)
[E2b verified repair](evidence/E2B/04500_05000_repair.json)
[E2b training cost](evidence/E2B/cost.json)
[E2c startup identity](evidence/startup/e2c_manifest.json)
