# 2026-12-25: which simulated hand and arm behaves like the robot
All 32 robot runs are the ruler (`robot_feat.py`). `armid.py`: the arm's response from 21 runs (80 ms dead time, 40 ms lag). `croll4.py`: whole runs of any policy on the GPU,
every robot with its own hand from a file. `eki.py`/`eki2.sh`: ensemble Kalman fit of the hand (79 unknowns) to the runs of v42000, s39000 and x41000.
`valid.py`: whole clip on the fitted hands, success per policy against the robot. `holdout.py`: the same with the policies of 2026-12-23, which the fit never saw.
`eki3.sh`: the whole clip with v42, s39, h1 (hands `ke3`); `eki4.sh`: with x41 too, in small parts beside a training; `widen.py`: a harder exam around the fitted hands.
`eki_mj.py`/`eki_mj.sh`: the same fit for the two-arm simulation (MuJoCo, real inference code and arm controller), `mjfit.sh`/`mjsum.py`: fitted hands as its exam.
Until 01:45 croll2/3/4 used the default action scaling (20 mm, 10 deg, no low-pass) instead of the policy's (25 mm, 15 deg, 0.3/0.2): earlier GPU results have wrists that are too weak.
