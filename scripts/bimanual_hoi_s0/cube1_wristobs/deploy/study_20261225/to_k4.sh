# after new1_k3 checkpoint 6000: stop it and let the full recipe go on from new1_k1 checkpoint 10000 at the full learning rate (new1_k4, to 20000): does more training alone reach 46000s level?
cd /DATA/dexgym/wristobs; echo 1000 > /proc/self/oom_score_adj; R=code/artifacts/cube_new1/runs
until [ -s $R/new1_k3/checkpoint_06000.pt ] && [ -s $R/new1_k3/checkpoint_06000.actor.pt ]; do sleep 4; pgrep -f "v1g_trai[n].*runs/new1_k3 " > /dev/null || { echo "k3 gone early"; exit 1; }; done; sleep 15
p=$(pgrep -f "v1g_trai[n].*runs/new1_k3 "); echo "$(date +%T) stop k3: $p"; kill -TERM $p
for i in $(seq 90); do pgrep -f "v1g_trai[n].*runs/new1_k3 " > /dev/null || break; sleep 2; done; pgrep -f "v1g_trai[n].*runs/new1_k3 " > /dev/null && { echo "k3 does not stop"; exit 2; }
for i in $(seq 300); do [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] && break; sleep 2; done
(LR=1 END=20000 setsid nohup bash start_fine.sh k4 k1 10000 0 > logs/start_k4.log 2>&1 < /dev/null &); echo "$(date +%T) k4 started"
sleep 60; FIRST=11000 setsid nohup bash tmp/watch_k1b.sh k4 > logs/watch_k4.log 2>&1 < /dev/null &
