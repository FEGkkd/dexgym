# go_k7.sh: when k6 has saved 20000, go on from it with the reward for fingers that press (chris 2026-12-25 15:37: the hand only makes the shape, it does not press)
cd /DATA/dexgym/wristobs; D=code/artifacts/cube_new1/runs/new1_k6
until [ -s $D/checkpoint_20000.pt ] && [ -s $D/checkpoint_20000.actor.pt ]; do sleep 5; done; sleep 25
P=$(pgrep -f "v1g_trai[n].*runs/new1_k6 "); echo "$(date +%T) stopping k6: $P"; [ -n "$P" ] && kill -TERM $P
until ! pgrep -f "v1g_trai[n].*runs/new1_k6 " >/dev/null && grep -q "k6_*20000" logs/watch_k6.log && [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ]; do sleep 5; done
echo "$(date +%T) starting k7"
(LOADED_CONTACT=0.2,4 HAND_REACH=-5,1 ARM_SPEED=artifacts/cube_new1/banks/arm_speed_new1_low.npz,0.8,0.02 END=24000 nohup setsid bash start_fine.sh k7 k6 20000 0 > logs/start_k7.log 2>&1 < /dev/null &)
sleep 90; FIRST=21000 nohup setsid bash tmp/watch_k7.sh k7 > logs/watch_k7.log 2>&1 < /dev/null &
