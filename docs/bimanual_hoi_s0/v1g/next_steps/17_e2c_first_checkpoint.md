# E2c at 1,000 updates

The H8 experiment with a decaying zero-residual Actor prior crossed
the 139-control median floor at its first checkpoint.

| Backend | Five nominal frame-zero trials | Median |
|---|---|---:|
| Native | 149, 149, 149, 149, 149 | 149 |
| Warp | 148, 140, 139, 163, 151 | 148 |

The first Native and Warp trials both stopped after sustained
orientation tracking error. Their requested left wrist-translation
P95 values were 17.99 mm and 19.10 mm, above the final 15 mm target.
No wrist translation vector was saturated in those two trials.

The training log at update 1,000 records a zero-action weight of
0.85025, a nonzero action L2 loss of 0.02905 and an actual Actor
parameter update. These data verify that E2c used its registered
learning difference during physical training.

[E2c first-frame trial evidence](evidence/E2C/01000.json)
[E2c training metrics at the same checkpoint](evidence/E2C/01000_training_metrics.json)
