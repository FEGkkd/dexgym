# go_zero.sh NAME [FIRST_END]: from zero, original speed, no checkpoint of any earlier policy (chris 2026-12-25 20:05: must reach and beat the best robot policy, fc@46000, in the exams).
# Settings of start_base.sh plus what the robot runs of 2026-12-25 asked for: free fingers, any three fingers press, momentary loss of grip on faces and edges. The hand's gaps grow in from iteration 2500 on.
cd /DATA/dexgym/wristobs; N=new1_${1:?name}; export END=${2:-17000} FINGER_ROOM=2 HAND_IMITATION=0.5 LOADED_CONTACT=0.2,4,3 HAND_REACH=-5,1 ARM_SPEED=artifacts/cube_new1/banks/arm_speed_new1_low.npz,0.8,0.02 FINGER_SLIP=${FINGER_SLIP:-2,0.1,0.4,0.1,0.4}
nohup setsid bash start_base.sh $N 0 > logs/start_$1.log 2>&1 < /dev/null &
