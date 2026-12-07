# E1 decision and E2a launch

E1 hit the preregistered three-probe guard twice. The table shows
frame-zero Native control counts, with a floor of 139 controls.

| Attempt | Update 2,000 | Update 2,500 | Update 3,000 |
|---|---:|---:|---:|
| Original | 2 | 89 | 79 |
| After verified WM-only repair | 2 | 2 | 21 |

The post-repair Warp median at 3,000 was 22 controls. The 1,000-update
candidate and complete rollback report remain available. E1 is marked FAIL
by the guard before the 6,000-update gate, so no 6,000-update comparison
metrics are synthesized.

The next registered configuration is Task-V1-H-E2A. It started a fresh
4096-world seed-49 run with H8 imagination and 0.30 bootstrap. The
25 mm / 15 degree wrist bounds, exploration, task reward, gravity, reference,
reset distribution and 165-collider scene follow E1. The same per-backend
zero-residual floor and nominal evaluation protocol apply.

[E1 final status](evidence/E1/stage.json)
[E2a start manifest](evidence/startup/e2a_manifest.json)
