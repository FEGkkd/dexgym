# switch_n5.sh: n4 (from n3's 10000 at a quarter of the actor's learning rate) stayed low at 11000 (98 kept / 71 within 30 deg of 202; n3's 8000: 146/131), so go back to n3's checkpoint 8000 and go on from there as new1_n5, also at a quarter; all else as in n3
cd /DATA/dexgym/wristobs; [ -s code/artifacts/cube_new1/runs/new1_n3/checkpoint_08000.pt ] || { echo "no checkpoint 8000"; exit 1; }
python3 tmp/prog.py logs/new1_n4.log 1 | cut -c1-60; pkill -TERM -f "v1g_trai[n].*runs/new1_n4 "; for i in $(seq 60); do pgrep -f "v1g_trai[n].*runs/new1_n4 " > /dev/null || break; sleep 3; done
for i in $(seq 60); do [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] && break; sleep 3; done
LR=0.25 FINGER_SLIP=3,0.1,0.4,0.1,0.6 FINGER_SLIP_FREE=0.2 bash tmp/go_n4.sh n5 n3 8000 17000; sleep 30; tail -2 logs/start_n5.log; date +%T; exec bash tmp/watch_zero.sh n5 9000 > logs/watch_n5.log 2>&1
