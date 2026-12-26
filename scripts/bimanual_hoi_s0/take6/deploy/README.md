# take6 on the robot

One hand, two hands, the other hand, 40.4 s. The left hand holds the block from the start, the right hand has it at the end. Nothing here is installed until chris says so; the block task's files stay as they are.

| File | What |
|---|---|
| `pose_core.py` | The inference code the block task has installed, plus one network part per hand (package with `hand_role`, 1205 columns). Not included: the shared copy's correction of swapped block ends, which is not installed either. |
| `pose_drive.py` | The installed policy process; the recorder takes the number of columns from the package (it was fixed at 1199, take6 would have run without a recording), also keeps the motor loads, reserves its disk room at the start, and no run starts without room for a record. |
| `read_run.py` | Reads one record: block, fingers and load over the whole run and in the four stretches where the simulated drops begin. |
| `pose_input.json` | Policy name; topic, limits and measured finger and hand corrections as for the block task. |
| `platform/` | `take6_frame0.py` (mode), `take6_local.py` (launcher), patches of `session.py`, `worker.py` and the page, `test_take6_frame0.py`. |
| `install.sh` | `check` (dry run), `install`, `undo`. |
| `test_core.py` | Recorded robot runs of the block task through the installed code and this one: must give the same bits. |
| `flow_test.sh`, `flow_test.py`, `fake_ros.py` | The whole run through Session and policy process without a robot and without any ROS node. |
| `sim_local.sh`, `sim_local.py`, `sim_table.py` | The two-arm simulation on the workstation, with the platform's own way from Home and a person who lets go before the start. |

## Order of a run

Prepare: both arms go to the start, both hands stay 15 deg wider open than the start shape. The block goes into the left hand, palm up, long side across the palm, and somebody keeps hold of it. Close. Let go. Start. After 2021 controls the last command stays until Stop; the fingers lose their force then, so catch the block first.

## Records

Every run leaves `~/.local/state/dex-sim2real/pose_runs/<start time>/` (45 MB), 50 rows a second from Start to Stop: `poses.npy` every block pose as it arrived, `cmd.npy` the command (two wrist poses, 40 fingers), `joints.npy` the measured angles (14 arm, 40 finger), `effort.npy` arm torque and finger reading of the drivers in the same order, `obs.npy`, `info.npy`, `meta.json` with the columns. The finger command after the platform's own limits and the time before Start are in `trace-<session>.jsonl` one folder up. The hand driver does not name the unit of its reading; in the recordings of 2026-12 it ends at 1.5, where the drives are limited to 1.5 A. The joint commands the controller solves for the arms are not recorded here.

Look first at 3.7-4.1, 14-17.6, 23-27.5 and 28-29 s after Start: `python3 read_run.py` (newest record).

## Tests (all without ROS: the platform may be open)

    python3 -B test_core.py                                            58 recorded runs, about 80 s
    flow_test.sh SIM2REAL_COPY POLICY_DIR ok|gap|lost                  about 80 s each, in real time
    TAKE6_DIR=POLICY_DIR python -B test_take6_frame0.py                in a patched copy of the platform folder
    sim_local.sh BUNDLE.npz OUT_DIR WORKERS CASES.json                 cases from ../twoarm_cases.py, new fields in sim_local.py

## Results with take6_r21_long@20000 (2026-12-26, simulation only, never on the robot)

48 runs each, exam hands sa1 and sa2, 24 of each; whole = 40.4 s without losing the block.

| Before the start | Whole | Lost in the first 10 s (left hand alone) |
|---|---|---|
| held until the start, 5 mm / 5 deg off | 29 (17 + 12) | 0 |
| platform order, let go 6 s before the start, 5 mm / 5 deg | 27 (18 + 9) | 1 |
| the same, 10 mm / 10 deg | 24 (15 + 9) | 4 |
| the same, 15 mm / 15 deg | 23 (15 + 8) | 15 |

Start limit in `pose_input.json`: 15 mm / 15 deg refuses the start, 10 mm / 10 deg shows a hint. Measured on the 144 runs that let go first (offset as the localisation shows it at the start; 20 of them lost the block in the first 10 s):

| Limit | Starts allowed | Early losses among them | Refused of the 48 placed within 5 mm / 5 deg |
|---|---|---|---|
| 10 mm / 10 deg | 32 | 2 (6 %) | 23 |
| 12 mm / 12 deg | 64 | 3 (5 %) | 9 |
| 15 mm / 15 deg | 92 | 6 (7 %) | 0 |
| 20 mm / 20 deg | 129 | 12 (9 %) | 0 |
| none | 144 | 20 (14 %) | 0 |

When the start is refused after closing: catch the block, Stop, prepare again.

After closing the left hand alone held the block for 10 s in 160 of 160 tries, up to 20 mm / 20 deg off. Way from Home: 13.5 s, nothing refused, no contact, largest arm lag 2.3 deg; whole runs 4.64 deg (stop line 6).
