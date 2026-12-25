# FINGER_SLIP=... [FINGER_SLIP_FREE=P] [LR=0.25] go_on.sh NAME FROM ITER [END]: the run from zero goes on under the final settings of 2026-12-25 (chris 20:05: from zero, original speed, must reach and beat the best robot policy in the exams).
# FROM must itself be a run from zero (go_zero.sh) stopped before the hand's gaps begin to grow in (iteration 2500), so that the result is one training from zero.
# 2026-12-26 02:15, measured by the sim-align thread: finger delay on top of the drive 0 to 0.025 s (was 0.005 to 0.06: the training's fingers were about 20 ms slower than the robot's), dry joint friction 0.15 to 2.2 deg (robot about 1.6 x the measured table).
# Changed against go_zero.sh: the wrist path of the reference smoothed as on the robot (clip new1m), sensor noise three to four times the robot's instead of eight, constant finger errors 0.02 rad instead of 0.035, and SLIP as fitted to the robot runs.
cd /DATA/dexgym/wristobs; N=${1:?name}; R=code/artifacts/cube_new1/runs; mkdir -p code/artifacts/cube_new1m/runs
ln -sfn ../../cube_new1m/runs/new1_$N $R/new1_$N; ln -sfn ../../cube_new1m/runs/new1_$N.args $R/new1_$N.args
export TRAJ=new1m FINGER_ROOM=2 HAND_IMITATION=0.5 LOADED_CONTACT=0.2,4,3 HAND_REACH=-5,1 ARM_SPEED=artifacts/cube_new1m/banks/arm_speed_new1m_low.npz,0.8,0.02
export FINGER_OFFSET=0.02 FINGER_NOISE_DEG=0.25 WRIST_NOISE=0.5,0.25 VISION_RANGES=0.84,1.2,0,1,1.2 FINGER_SLIP=${FINGER_SLIP:?slip range} FINGER_SLIP_FREE=${FINGER_SLIP_FREE:-} FINGER_LAG=${FINGER_LAG:-0,0.025} JOINT_FRICTION=${JOINT_FRICTION:-0.15,2.2} LR=${LR:-1} END=${4:-17000}
nohup setsid bash start_fine.sh $N ${2:?from} ${3:?iteration} 0 > logs/start_$N.log 2>&1 < /dev/null &
