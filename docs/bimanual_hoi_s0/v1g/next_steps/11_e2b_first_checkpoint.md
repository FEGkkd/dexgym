# E2b at 1,000 updates

The higher-exploration H8 experiment completed the 500-update WM-only
warmup with 2,500 World Model updates and zero Actor or Critic updates.
It then reached the first actual policy checkpoint.

| Backend | Physical controls in five nominal frame-zero trials | Median | Zero-residual floor |
|---|---|---:|---:|
| Native | 72, 72, 72, 72, 72 | 72 | 139 |
| Warp | 79, 163, 142, 214, 131 | 142 | 139 |

The increase in nominal Warp survival at this checkpoint was uneven.
Three Warp runs exceeded the floor, while two remained below it and all
five Native runs remained below it. The experiment continues to the
registered checkpoints, with the guard sequence starting at 2,000 updates.

[E2b first checkpoint](evidence/E2B/01000.json)
