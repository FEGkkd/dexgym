# go_m1.sh FROM_ITER END [NAME]: slowed clip new1s (17.3 s, chris 2026-12-25 18:42) from k8 checkpoint FROM_ITER, all other settings as k8
cd /DATA/dexgym/wristobs; N=${3:-m1}; F=${1:?iteration}; R=code/artifacts/cube_new1/runs; mkdir -p code/artifacts/cube_new1s/runs
ln -sfn ../../cube_new1s/runs/new1_$N $R/new1_$N; ln -sfn ../../cube_new1s/runs/new1_$N.args $R/new1_$N.args
export TRAJ=new1s LOADED_CONTACT=0.2,4,3 HAND_REACH=-5,1 FINGER_ROOM=2 HAND_IMITATION=0.5 LR=0.5 ARM_SPEED=artifacts/cube_new1s/banks/arm_speed_new1s_low.npz,0.8,0.02 END=${2:-28000}
nohup setsid bash start_fine.sh $N k8 $F 0 > logs/start_$N.log 2>&1 < /dev/null &
