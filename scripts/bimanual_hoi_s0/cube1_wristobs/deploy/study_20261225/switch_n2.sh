# switch_n2.sh: my run new1_n1 (from zero, 20:08) goes on from its checkpoint 2000 as new1_n2 under the final settings (go_on.sh), before the hand's gaps begin at 2500
cd /DATA/dexgym/wristobs; C=code/artifacts/cube_new1/runs/new1_n1/checkpoint_02000.pt; until [ -s $C ]; do sleep 5; pgrep -f "v1g_trai[n].*runs/new1_n1 " > /dev/null || { [ -s $C ] || { echo "n1 gone"; exit 1; }; }; done
sleep 12; python3 tmp/prog.py logs/new1_n1.log 1 | cut -c1-60; pkill -TERM -f "v1g_trai[n].*runs/new1_n1 "; for i in $(seq 60); do pgrep -f "v1g_trai[n].*runs/new1_n1 " > /dev/null || break; sleep 3; done
for i in $(seq 60); do [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] && break; sleep 3; done
FINGER_SLIP=2,0.1,0.4,0.1,0.6 bash code/scripts/bimanual_hoi_s0/cube1_wristobs/go_on.sh n2 n1 2000 17000; sleep 20; tail -2 logs/start_n2.log; date +%T
