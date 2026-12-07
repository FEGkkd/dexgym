# Conditional 0-to-1g curriculum readiness

The study still starts its long-run candidate at normal gravity. If
the selected candidate's 10,000-update Native median is under 300 controls,
the supervisor records that trigger and starts a separate fresh G1500 run.
No gravity settings are changed in the E1 and E2 comparisons.

The G1500 ramp is 0g during prefill and the first formal update. It reaches
1g on update 1,500 and remains there. It preserves the full reference
episode, action and observation dimensions, 165 physical colliders and
the 1g independent evaluation. Checkpoints bind the ramp parameters and
restore the effective solver gravity before reconstructing the observation.

The physical control counter determines the gravity of each sampled Replay
row, including when the ring wraps. A WM window can span adjacent gravity
values. The Actor and Critic use the gravity of the sampled state. Gravity
features in the D0 normalizer use a known 1g scale because prefill is at
0g. The remaining normalization statistics still come from the physical
prefill.

The 16-world real Warp smoke performed fresh prefill, a checkpoint restore
at 0g, an H8 Actor/Critic update at nonzero ramp gravity, and an exact
checkpoint restore at that nonzero gravity. The gravity tests and existing
regressions passed (48 tests). No formal G1500 run is admitted before the
trigger. Formal acceptance remains pending on the live comparison path.

[Gravity smoke metrics](evidence/startup/gravity_smoke.jsonl)
