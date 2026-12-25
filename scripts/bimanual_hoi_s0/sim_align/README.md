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
| `compare.py`, `rank.py` | exam runs against robot runs; order of the policies |
| `finger_delay.py`, `arm_delay.py`, `training_finger_delay.py`, `joint_stall.py`, `finger_push.py` | single measurements |

**Which reading belongs to which command.** Robot: `joints.npy[k]` is read before command k (5 ms old). Exam: `hands.npz[k]` is the reading after command k, 20 ms later. Comparing both at the same index made the exam's finger delay 25 ms too long.

## Mechanisms

| Mechanism | Kind | Switch or key | Value for this task | Evidence |
|---|---|---|---|---|
| finger delay | hand | exam `hlag`, training `DEXGYM_FINGER_LAG` | exam 0.0095 s instead of 0.035; training 0 to 0.025 s | fingers in the air: robot 32 ms, exam 60 ms, training about 20 ms slower than the robot |
| dry joint friction | hand | exam `hfric`, training `DEXGYM_JOINT_FRICTION` | 1.64 x the measured table (exam had 0.76 x) | slow commands: joints stand still 30 % of the time on the robot, 15 to 19 % in the exam |
| drag of a touching finger | hand and object surface | exam `stick`, training `DEXGYM_FINGER_STICK` | off; 0 to 0.6 N only as a harder extra | **weak**: the kept-out runs of 2026-12-25 improve (6.8 to 5.9 deg, 1.35 x friction does nearly the same), but eight runs of 2026-12-24 that no fit has seen do not (median 4.5 deg with and without, rms 8.3 and 7.9). Not a proven cause |
| sudden slips | hand and object surface | exam `srate`, `slong`, `sleft`, training `DEXGYM_FINGER_SLIP` | rate, length and strength are choices | **not measured**: with the jitter below, a touching finger moves more than 3 mm along the block in 0.1 s in 44 to 57 % of the time on the robot, 39 to 46 % in the exam with slips, 38 to 44 % without; kept blocks and turn errors are the same too (`slide.py`, 12 hands per policy) |
| jitter of the localizer | sensing | `JIT` of `tracks.py`, analysis only | 0.8 mm and 1.6 deg per axis, not 0.35 and 0.8 | block pose while the hands are almost still, 0.1 to 0.8 s |

The larger turn error of the robot is real and not an error of the localizer: moving the block so that all pushing fingers touch it changes the pose by 2.6 to 3.2 deg on the robot and 2.3 to 2.9 deg in the exam, and does not reduce the robot's error;
a false turn of 8 deg put on the exam runs gives 6.3 to 6.7 deg (`pose_bias.py`). A steady error of a few degrees would not show.

Not causes of the late turns: total finger push, gap compliance, rolling and spin resistance of the pads, creep of the contact solver, pad softness, pose timing.

## Exam hands `sa1_hands.npz` (48 hands, 2026-12-26)

The other columns were fitted **without** `stick`, so the file can be used with stick 0; the scores below are with it.

Columns of `msx_hands.npz` plus `lag_s`, `turn_fit`, `roll`, `stick`; made by `hands_file.py fit/f3.npz sa1_hands.npz`. Runs that kept the block and stayed within 30 deg after 2 s (kept the block at all), group main, first 16 hands:

| Policy | Robot | Exam before (43 hands) | sa1 with `stick` (16 hands) | sa1, stick 0 (12 hands) | sa1, stick 0, no slips (12 hands) |
|---|---|---|---|---|---|
| fc_46000 | 3 of 6 (6 of 6) | 74 % (100 %) | 50 % (81 %) | 100 % (100 %) | 100 % (100 %) |
| k6_20000 | 0 of 4 (3 of 4) | 86 % (98 %) | 69 % (75 %) | 92 % (92 %) | 100 % (100 %) |
| k8_22000 | 6 of 9 (7 of 9) | 91 % (100 %) | 62 % (69 %) | 67 % (75 %) | 83 % (83 %) |
| v_42000 | 0 of 7 (6 of 7) | 28 % (60 %) | 12 % (31 %) | 33 % (75 %) | 33 % (92 %) |
| s_39000 | 0 of 5 (0 of 5) | not run | 6 % (38 %) | not run | not run |
| x_41000 | 0 of 2 (0 of 2) | not run | 6 % (44 %) | not run | not run |

Use it with **stick 0**: the share of kept blocks then fits the robot for these four policies, and v_42000 no longer drops the block too often.

Open: with stick 0 the exam is too easy on the turns. fc_46000 and k6_20000 stay within 30 deg almost always, on the robot in 3 of 6 and 0 of 4 runs. The block on the robot stops and jumps at 10 to 11.4 s (stands still 19 to 26 % of the time, exam 2 to 11 %). The cause is not known.
