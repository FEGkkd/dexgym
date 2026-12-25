# go_slow.sh FROMRUN ITER END NAME [EDGE]: slowed clip new1s (17.3 s, chris 2026-12-25 18:42) from checkpoint FROMRUN@ITER, settings as k8/m1, with the pressing reward paid in full only EDGE mm (8) or more from the edge of the block
cd /DATA/dexgym/wristobs; N=${4:?name}; P=${1:?run}; F=${2:?iteration}; R=code/artifacts/cube_new1/runs; mkdir -p code/artifacts/cube_new1s/runs
ln -sfn ../../cube_new1s/runs/new1_$N $R/new1_$N; ln -sfn ../../cube_new1s/runs/new1_$N.args $R/new1_$N.args
export TRAJ=new1s LOADED_CONTACT=0.2,4,3,10,${5:-8} HAND_REACH=-5,1 FINGER_ROOM=2 HAND_IMITATION=0.5 LR=0.5 ARM_SPEED=artifacts/cube_new1s/banks/arm_speed_new1s_low.npz,0.8,0.02 END=${3:?end}
nohup setsid bash start_fine.sh $N $P $F 0 > logs/start_$N.log 2>&1 < /dev/null &
