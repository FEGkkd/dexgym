# E1 at 1,000 updates

| Backend | Zero actions | Deterministic Actor trials | Median |
|---|---:|---|---:|
| native | 139 | 194, 194, 194, 194, 194 | 194 |
| warp | 139 | 202, 203, 201, 205, 200 | 202 |

The task's first nominal policy checkpoint exceeded the survival floor in both
backends. Each trial started from the same nominal reset at 1g. These repeats
measure nominal execution and do not replace perturbed-start evaluation.

At update 1,000 the physical training reward was 0.47076
and the per-control imagined return was 0.42341. Their signed difference
was -0.04735. Final E1 acceptance uses the registered
200-update windows at 2,000, 4,000 and 6,000.

All ten physical trial results and the matching checkpoint hash were retained
before a report-write failure on the torch device field. The fix reused the
learner's metadata serializer. The existing trial receipt was reused on exact
resume from update 1,000, and the physical learner subsequently advanced past
that boundary. The interrupted attempt and resume records are archived next
to this checkpoint's metrics.
