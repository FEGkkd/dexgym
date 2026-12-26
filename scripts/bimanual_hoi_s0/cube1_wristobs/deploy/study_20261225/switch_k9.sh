# switch_k9.sh: stop my run n6 (its exam results fall: 141 kept of 207 at 8000, 93 at 11000, 73 at 12000) and go on from the line from zero without free fingers, new1_k6's checkpoint 20000 (168/140), as new1_k9:
# everything measured on the robot since then is added (finger delay 0 to 0.025 s, joint friction 0.15 to 2.2 deg, momentary slips, sensor noise, smoothed wrist path of the reference), rewards and finger limits stay as in k6, actor's learning rate a quarter
cd /DATA/dexgym/wristobs; [ -s code/artifacts/cube_new1/runs/new1_k6/checkpoint_20000.pt ] || exit 1
pkill -TERM -f "v1g_trai[n].*runs/new1_n6 "; for i in $(seq 60); do pgrep -f "v1g_trai[n].*runs/new1_n6 " > /dev/null || break; sleep 3; done
for i in $(seq 60); do [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] && break; sleep 3; done
FINGER_ROOM= HAND_IMITATION= LOADED_CONTACT= LR=0.25 FINGER_SLIP=3,0.1,0.4,0.1,0.6 FINGER_SLIP_FREE=0.2 bash code/scripts/bimanual_hoi_s0/cube1_wristobs/go_on.sh k9 k6 20000 ${1:-34000}; sleep 30; tail -2 logs/start_k9.log; date +%T; ROOM=1 GRUN=new1_k6 exec bash tmp/watch_zero.sh k9 21000 > logs/watch_k9.log 2>&1
