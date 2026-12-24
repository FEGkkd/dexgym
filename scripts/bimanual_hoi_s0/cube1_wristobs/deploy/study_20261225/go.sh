cd /DATA/dexgym/wristobs; until [ -e tmp/m2/c/abl1.done ]; do sleep 1; done; until [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ]; do sleep 1; done
date +%T; setsid nohup bash start_base.sh new1_k0 0 > logs/start_k0.log 2>&1 < /dev/null &
