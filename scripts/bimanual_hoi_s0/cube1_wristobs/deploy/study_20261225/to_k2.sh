cd /DATA/dexgym/wristobs; echo 1000 > /proc/self/oom_score_adj; R=code/artifacts/cube_new1/runs
until [ -s $R/new1_k1/checkpoint_10000.pt ] && [ -s $R/new1_k1/checkpoint_10000.actor.pt ]; do sleep 4; pgrep -f "v1g_trai[n].*runs/new1_k1 " > /dev/null || { echo "k1 gone early"; exit 1; }; done; sleep 15
p=$(pgrep -f "v1g_trai[n].*runs/new1_k1 "); echo "$(date +%T) stop k1: $p"; kill -TERM $p
for i in $(seq 90); do pgrep -f "v1g_trai[n].*runs/new1_k1 " > /dev/null || break; sleep 2; done; pgrep -f "v1g_trai[n].*runs/new1_k1 " > /dev/null && { echo "k1 does not stop"; exit 2; }
until [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ]; do sleep 2; done
(setsid nohup bash start_fine.sh k2 k1 10000 0 > logs/start_k2.log 2>&1 < /dev/null &); echo "$(date +%T) k2 started"
FIRST=11000 setsid nohup bash tmp/watch_k1b.sh k2 > logs/watch_k2.log 2>&1 < /dev/null &
