# switch_n3.sh: my run new1_n2 goes on from its checkpoint 5000 as new1_n3 with a slipping rate of its own in every episode (0 to 3 per second, a fifth of the episodes none) instead of 2 for all
cd /DATA/dexgym/wristobs; C=code/artifacts/cube_new1/runs/new1_n2/checkpoint_05000.pt; until [ -s $C ]; do sleep 5; pgrep -f "v1g_trai[n].*runs/new1_n2 " > /dev/null || { [ -s $C ] || { echo "n2 gone"; exit 1; }; }; done
sleep 12; python3 tmp/prog.py logs/new1_n2.log 1 | cut -c1-60; pkill -TERM -f "v1g_trai[n].*runs/new1_n2 "; for i in $(seq 60); do pgrep -f "v1g_trai[n].*runs/new1_n2 " > /dev/null || break; sleep 3; done
for i in $(seq 60); do [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] && break; sleep 3; done
FINGER_SLIP=3,0.1,0.4,0.1,0.6 FINGER_SLIP_FREE=0.2 bash code/scripts/bimanual_hoi_s0/cube1_wristobs/go_on.sh n3 n2 5000 17000; sleep 30; tail -2 logs/start_n3.log; date +%T; exec bash tmp/watch_zero.sh n3 6000 > logs/watch_n3.log 2>&1
