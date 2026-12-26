# go_k6.sh: when k5 has saved 17000, go on from it with the arm-speed cost added (the robot stopped twice at 4.8 s because the right wrist turned round at full speed)
cd /DATA/dexgym/wristobs; D=code/artifacts/cube_new1/runs/new1_k5
until [ -s $D/checkpoint_17000.pt ] && [ -s $D/checkpoint_17000.actor.pt ]; do sleep 5; done; sleep 25
P=$(pgrep -f "v1g_trai[n].*runs/new1_k5 "); echo "$(date +%T) stopping k5: $P"; [ -n "$P" ] && kill -TERM $P
until ! pgrep -f "v1g_trai[n].*runs/new1_k5 " >/dev/null && grep -q "k5_*17000" logs/watch_k5.log && [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ]; do sleep 5; done
echo "$(date +%T) starting k6"
(HAND_REACH=-5,1 ARM_SPEED=artifacts/cube_new1/banks/arm_speed_new1_low.npz,0.8,0.02 END=23000 nohup setsid bash start_fine.sh k6 k5 17000 0 > logs/start_k6.log 2>&1 < /dev/null &)
sleep 90; FIRST=18000 nohup setsid bash tmp/watch_k6.sh k6 > logs/watch_k6.log 2>&1 < /dev/null &
