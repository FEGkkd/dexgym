# E2a decision and E2b launch

After the verified WM-only repair, E2a recorded Native control counts of
117, 85 and 82 at updates 4,500, 5,000 and 5,500. The three successive
values below the 139-control floor triggered the second guard stop.
E2a is FAIL under the registered protocol. Its 4,000-update Native
checkpoint is retained. At that update the Warp median was 103,
below its own floor. The 6,000-update formal comparison was not reached.

Task-V1-H-E2B has begun from scratch with seed 49 and 4096 worlds.
It retains H8 and 0.30 bootstrap. Nominal exploration before clipping
and vector projection is 0.06 rad for fingers, 5 mm per wrist translation
axis, and 3 degrees per wrist rotation axis. With the frozen action
scales these correspond to normalized standard deviations of
0.24, 0.20 and 0.20 respectively. The manifest's global nominal noise
scalar is recorded separately from the physical per-axis scales.

[E2a final outcome](evidence/E2A/stage.json)
[E2a train cost](evidence/E2A/cost.json)
[E2b start manifest](evidence/startup/e2b_manifest.json)
