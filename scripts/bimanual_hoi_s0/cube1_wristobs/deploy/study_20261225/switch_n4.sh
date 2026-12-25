# switch_n4.sh: my run new1_n3 goes on from its checkpoint 10000 as new1_n4 with a quarter of the actor's learning rate; everything else as in n3 (also its localisation noise of 2 mm and 2 deg)
cd /DATA/dexgym/wristobs; C=code/artifacts/cube_new1/runs/new1_n3/checkpoint_10000.pt; until [ -s $C ]; do sleep 5; pgrep -f "v1g_trai[n].*runs/new1_n3 " > /dev/null || { [ -s $C ] || { echo "n3 gone"; exit 1; }; }; done
sleep 12; python3 tmp/prog.py logs/new1_n3.log 1 | cut -c1-60; pkill -TERM -f "v1g_trai[n].*runs/new1_n3 "; for i in $(seq 60); do pgrep -f "v1g_trai[n].*runs/new1_n3 " > /dev/null || break; sleep 3; done
for i in $(seq 60); do [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] && break; sleep 3; done
LR=0.25 FINGER_SLIP=3,0.1,0.4,0.1,0.6 FINGER_SLIP_FREE=0.2 bash tmp/go_n4.sh n4 n3 10000 17000; sleep 30; tail -2 logs/start_n4.log; date +%T; exec bash tmp/watch_zero.sh n4 11000 > logs/watch_n4.log 2>&1
