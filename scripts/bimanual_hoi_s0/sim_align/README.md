# Aligning the simulation with robot records (block turning, clip new 1)

Evidence and numbers here hold for **this task only**. Other objects need their own check. Nothing here changes a default.

Data goes to `artifacts/sim_align/` (not in git). Python: `~/miniconda3/envs/manus_wuji_real/bin/python`.

| File | What it does |
|---|---|
| `common.py`, `hand.py`, `tracks.py` | robot and exam runs on one clock; contact table of every run |
| `replay.py` | short replay: the simulation starts on the recorded state, gets the recorded commands, holds the block on its recorded path and lets it go every 0.2 s |
| `fit.py` | fits the hands (zero angles, place on the arm, strength, friction, thickness, delay, joint friction, drag) to short replays; half of the runs are kept out |
| `hands_file.py` | fitted hands as a file for the two-arm exam |
| `exam_cases.py`, `exam.sh`, `check_sim_hold.patch` | two-arm exam for a hands file; the patch adds the case keys `turn`, `stick`, `noslip` to `check_sim_hold.py` |
| `compare.py`, `rank.py`, `agree.py`, `when.py` | exam runs against robot runs: errors, order of the policies, probability of the robot's results, times of the losses |
| `unseen_runs.py`, `variants.py`, `second_turn.py`, `block_height.py` | short replays of runs no fit has used; single changes of the contact; the second turn |
| `slide.py`, `pose_bias.py` | sliding of the fingers; is the turn error an error of the localizer? |
| `finger_delay.py`, `arm_delay.py`, `training_finger_delay.py`, `joint_stall.py`, `finger_push.py` | single measurements |

**Which reading belongs to which command.** Robot: `joints.npy[k]` is read before command k (5 ms old). Exam: `hands.npz[k]` is the reading after command k, 20 ms later. Comparing both at the same index made the exam's finger delay 25 ms too long.

## Mechanisms

| Mechanism | Kind | Switch or key | Value for this task | Evidence |
|---|---|---|---|---|
| finger delay | hand | exam `hlag`, training `DEXGYM_FINGER_LAG` | exam 0.0095 s instead of 0.035; training 0 to 0.025 s | fingers in the air: robot 32 ms, exam 60 ms, training about 20 ms slower than the robot |
| dry joint friction | hand | exam `hfric`, training `DEXGYM_JOINT_FRICTION` | 1.64 x the measured table (exam had 0.76 x) | slow commands: joints stand still 30 % of the time on the robot, 15 to 19 % in the exam |
| drag of a touching finger | hand and object surface | exam `stick`, training `DEXGYM_FINGER_STICK` | **off, do not use** | short replays: fitted again with and without it (friction at most 0.5 in both), kept-out runs of 2026-12-25 6.0 and 6.4 deg, eight unseen runs of 2026-12-24 the same. Whole runs, same 24 hands at 0, 0.15, 0.3, 0.45 N: 39000 fails more often, but at 4.1 s, where it was fine on the robot, and v_42000 loses the block in 16 to 20 of 24 runs (robot 1 of 7) |
| resistance of the pads to rolling and to turning on the spot | hand and object surface | exam `roll`, `tors` (columns of sa1, sa2), training `DEXGYM_FINGER_PADS` (commit fd5c25aa, branch claude/project-thread-qfox6i, not in this branch) | exam about 6 and 5 mm x normal force; **the training has none** (condim 3). Suggested for training: 0 to 6 and 0 to 8 mm, one draw per episode | fitted again without rolling / without both (`OFF=roll`, `OFF=roll,spin`): kept-out runs 7.0 / 7.1 deg instead of 6.4, eight unseen runs of 2026-12-24 8.0 / 8.5 instead of 7.4. Whole runs: k8_22000 loses the block in 13 of 24 with it (at 9.6 to 10.9 s), in 1 and 0 without; robot 2 of 9, at 10.2 and 11.0 s. So it is what makes the third turn fail, and sa2 has rather too much of it |
| sudden slips | hand and object surface | exam `srate`, `slong`, `sleft`, training `DEXGYM_FINGER_SLIP` | rate, length and strength are choices | **not measured**: with the jitter below, a touching finger moves more than 3 mm along the block in 0.1 s in 44 to 57 % of the time on the robot, 39 to 46 % in the exam with slips, 38 to 44 % without; kept blocks and turn errors are the same too (`slide.py`, 12 hands per policy) |
| jitter of the localizer | sensing | `JIT` of `tracks.py`, analysis only | 0.8 mm and 1.6 deg per axis, not 0.35 and 0.8 | block pose while the hands are almost still, 0.1 to 0.8 s |

The larger turn error of the robot is real and not an error of the localizer: moving the block so that all pushing fingers touch it changes the pose by 2.6 to 3.2 deg on the robot and 2.3 to 2.9 deg in the exam, and does not reduce the robot's error;
a false turn of 8 deg put on the exam runs gives 6.3 to 6.7 deg (`pose_bias.py`). A steady error of a few degrees would not show.

Not causes of the late turns: total finger push, gap compliance, creep of the contact solver, pad softness, pose timing.

## Exam hands (48 each)

`sa2_hands.npz` (2026-12-26, from `fit/g0.npz`: drag fixed at 0, friction at most 0.5) replaces `sa1_hands.npz` (from `fit/f3.npz`, column `stick` 0 to 0.6 N, set it to 0). Both have the columns of `msx_hands.npz` plus `lag_s`, `turn_fit`, `roll`, `stick`. Hardness of the skin and slips are copied from msx, not fitted.
Short replays of kept-out runs: sa1 6.75 deg, sa2 6.39 deg. Exam group main, first 24 hands, runs that lost the block / kept it but were once more than 30 deg off after 2 s / stayed within 30 deg:

| Policy | Robot | sa1, stick 0 | sa2 | Lost at (robot) | Lost at (sa2) |
|---|---|---|---|---|---|
| fc_46000 | 0 / 3 / 3 | 0 / 0 / 24 | 0 / 2 / 22 | - | - |
| k6_20000 | 1 / 3 / 0 | 4 / 0 / 20 | 5 / 3 / 16 | none (one run ended by a stalled program at 6.7 s) | 10.8 s |
| k8_22000 | 2 / 1 / 6 | 7 / 2 / 15 | 13 / 0 / 11 | 10.2 and 11.0 s | 9.6 to 10.9 s |
| v_42000 | 1 / 6 / 0 | 4 / 8 / 12 | 7 / 12 / 5 | 3.5 s | 2.8 to 3.4 s |
| s_39000 | 5 / 0 / 0 | 4 / 5 / 15 | 7 / 6 / 11 | from 9.5 s | 9.3 to 11.5 s, two at 3.7 s |
| x_41000 | 2 / 0 / 0 | 10 / 8 / 6 | 15 / 5 / 4 | first turns | 2.8 to 4.1 s |

`agree.py` (log10 of the probability of the robot's results, higher is better, a perfect exam about -6): sa1 with stick 0 -17.4, with 0.15 / 0.3 / 0.45 N -14.4 / -12.2 / -14.5, sa2 -11.1.

## The second turn (open)

fc_46000, k6_20000 and k4_15000 go more than 30 deg off at 4.2 to 4.5 s on the robot in 6 of 11 runs and catch up; hardly ever in the exam.

- With the wrists and fingers where they are in the exam (within 1 to 3 mm, 1 to 3 deg), the robot's block is 4 to 9 mm higher from 4.2 to 4.5 s and 5 to 22 deg behind: it rolls over its edge on the right little finger more slowly, and the left little finger reaches it 0.2 to 0.3 s later (`block_height.py`).
- `second_turn.py`: from the robot's state at 3.3 s and with its commands, the simulation of sa2's fit lags 6 to 20 deg where the robot lags 17 to 33.
- `variants.py`: no single change of the contact closes it (block weight and size, rolling and spin resistance, hardness, friction, strength and thickness of single fingers, real outline of the links).
- A fit with releases of 0.5 s and double weight on this turn (`LONG=1 W2=2`, started from a fit on this turn alone) closes it in the replays without anything new: kept-out runs 6.1 deg instead of 6.4 over the whole motion, second turn 0.5 s after release 6.7 instead of 9.8.
  In whole exam runs it does not: fc_46000 lags 4 deg at 4.2 to 4.8 s (robot 17), and k6_20000 loses the block in 12 of 24 runs. So sa2 stays. How the block enters the turn matters as much as the contact in it.

## Other open points

- Third turn: the losses come at the right time now, but the typical error is still half to two thirds of the robot's, and the block stands still 3 to 9 % of the time at 10 to 11.4 s (robot 19 to 26 %).
- sa2 is too strict with k8_22000 and too mild with 39000. Do not rank policies by small differences.
