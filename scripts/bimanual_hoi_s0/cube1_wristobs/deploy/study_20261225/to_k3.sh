# after new1_k2's checkpoint 11000: stop it (state kept) and start new1_k3, the leaner recipe from zero, for a comparison with new1_k1 at the same iterations
cd /DATA/dexgym/wristobs; echo 1000 > /proc/self/oom_score_adj; R=code/artifacts/cube_new1/runs
until [ -s $R/new1_k2/checkpoint_11000.pt ] && [ -s $R/new1_k2/checkpoint_11000.actor.pt ]; do sleep 4; pgrep -f "v1g_trai[n].*runs/new1_k2 " > /dev/null || { echo "k2 gone early"; exit 1; }; done; sleep 15
p=$(pgrep -f "v1g_trai[n].*runs/new1_k2 "); echo "$(date +%T) stop k2: $p"; kill -TERM $p
for i in $(seq 90); do pgrep -f "v1g_trai[n].*runs/new1_k2 " > /dev/null || break; sleep 2; done; pgrep -f "v1g_trai[n].*runs/new1_k2 " > /dev/null && { echo "k2 does not stop"; exit 2; }
for i in $(seq 300); do [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] && break; sleep 2; done
(LEAN=1 setsid nohup bash start_base.sh new1_k3 0 > logs/start_k3.log 2>&1 < /dev/null &); echo "$(date +%T) k3 started"
sleep 60; FIRST=3000 setsid nohup bash tmp/watch_k1b.sh k3 > logs/watch_k3.log 2>&1 < /dev/null &
