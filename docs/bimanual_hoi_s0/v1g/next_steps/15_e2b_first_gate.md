# E2b first 6,000-update qualification and rollback

The first full E2b qualification failed. Native and Warp medians fell
to 87 and 94 controls. Native had also fallen below 139 at updates
5,000 and 5,500, with 108 and 99 controls respectively. The guard restored
the latest qualified Native anchor at 4,500.

The trailing 200 updates at 6,000 produced these measured outcomes.

| Criterion | Result |
|---|---|
| Training reward | 0.42134 versus a 0.43706 minimum |
| Physical contact fractions | Left 0.74544 and right 0.79666, above prefill by 0.14800 and 0.13258 |
| Median survival | 87 Native and 94 Warp, both below 139 |
| Wrist bounds and saturation | Failed the prescribed wrist gate |
| Imagined return per control minus physical reward | +0.07184 versus absolute limit 0.05 |

The first-attempt assessment is archived separately from the repaired
learner lineage. The repair uses the recorded 4,500 package and keeps both
policy networks and their running normalizers frozen for 500 training iterations,
with five WM optimizer steps per iteration.

[First E2b 6,000-update decision](evidence/E2B/first_gate_06000.json)
[First E2b 6,000-update trial evidence](evidence/E2B/first_attempt_06000.json)
