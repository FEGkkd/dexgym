# Stage 0 result and E1 startup

The measured Native and Warp floor is 139 observed controls in each backend
(2.78 seconds). The failing solved interval is included. In both cases, the
termination was ten consecutive controls above 90 degrees of orientation error.
Neither run terminated for a drop, solver overflow, or a numerical failure.
The local Native result is six controls below the approximate 145-control
external observation.

| Hand-object penetration over 26 windows per backend | Native | Warp |
|---|---:|---:|
| Observed controls | 5,200 | 5,200 |
| Controls above 3 mm | 22 (0.423%) | 98 (1.885%) |
| Controls above 5 mm | 8 (0.154%) | 1 (0.019%) |
| Maximum across all windows | 22.620 mm | 5.640 mm |
| Maximum on the frame-zero survival replay | 1.776 mm | 2.428 mm |

The Native window maximum occurred in the start-200 diagnostic window at
reference frame 322. The Warp maximum occurred in the start-960 window at
frame 1002. The diagnostic windows include controls after tracking failure
would have stopped the policy. Both direct-reference replays solved all
1,232 requested controls. Their full execution is a forensic trace and
does not change the 139-control acceptance floor.

Pairing the same start and control offset across the 26 windows gives a
median absolute depth difference of 0.107 mm and a P95 of 0.971 mm. Six
paired controls exceeded 3 mm in both backends, while 16 exceeded it only
in Native and 92 only in Warp. The first-frame survival trace gives a P95
difference of 1.010 mm. The pairing compares rollout offsets after the same
reset, and the two solvers may subsequently visit different physical states.
[Paired depth statistics](evidence/zero_residual/depth_pair_comparison.json)

The frozen inputs, exact termination, per-control depth, and solver audit
are in [the paired floor JSON](evidence/zero_residual/zero_residual_floor.json).
The Ubuntu run retains both raw frame-zero traces and independent backend
logs.

## E1 launch verification

The actual manifest records 4096 worlds, seed 49, normal gravity, 25-mm
wrist translation, zero persistent and immediate depth penalties, and
terminate_on_penetration=false. It binds the source revision c1cf485 and
the paired zero-residual file hash. The fresh prefill executed 262,144
valid controls and 2,621,440 physics substeps, without solver overflow or
numerical failures. Its mean physical reward was 0.568959, so the E1
training-return lower bound is 0.548959 under the registered rule.
The 16-world E2c implementation smoke separately completed H8 forward and
backward, with one Actor update, ten World Model updates and twenty Critic
updates. It is excluded from the formal E1/E2 data. The 46 existing
regression tests passed after integration.
