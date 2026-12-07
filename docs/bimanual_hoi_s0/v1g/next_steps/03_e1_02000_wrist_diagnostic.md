# E1 at 2,000 updates

All five Native and all five Warp rollouts solved two controls from frame
zero. The next wrist command was infeasible at reference frame 3 (60 ms).
The left requested wrist translation P95 was about 25 mm. In the two
solved controls half of the wrist translation vectors reached their
configured bound. The 1,000-update trusted checkpoint remains available.

The trailing 200 training updates had mean physical reward 0.44473 and
per-control imagined return 0.44230. The gap was -0.00243, despite the
large nominal rollout regression. These averages do not localize the
failure to the first grasp.

## Same-reset wrist ablation

The 2,000-update actor was held fixed. Each Native 1g test started from the
same reference frame and used a 16-control budget. A test either executed
the requested sequence or stopped at the normal task boundary.

| Requested policy action | Solved controls | Peak hand-object depth |
|---|---:|---:|
| Original | 2/16 | 6.42 mm |
| Left wrist translation zero | 2/16 | 7.43 mm |
| Left wrist rotation zero | 16/16 | 5.04 mm |
| Left wrist translation and rotation zero | 16/16 | 8.42 mm |
| Both wrists zero | 16/16 | 1.33 mm |
| All residual actions zero | 16/16 | 1.23 mm |

Suppressing just the left rotation removes the immediate command
infeasibility in this controlled check. Suppressing both wrists also
reduces depth over the observed 16 controls. This is localization of
one failure and does not qualify an ablated policy.

[Nominal evaluation](evidence/E1/first_attempt_02000.json)
[Wrist ablation](evidence/E1/02000_wrist_ablation.json)
