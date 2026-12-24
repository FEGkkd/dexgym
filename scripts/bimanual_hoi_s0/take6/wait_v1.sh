# Start version 1 as soon as the sim2real trainings and their tests have left card 1 (they write logs/pair.all).
until [ -e /DATA/dexgym/wristobs/logs/pair.all ] && [ "$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ]; do sleep 10; done
echo "card 1 free $(date)"
exec bash /DATA/dexgym/take6/code/scripts/bimanual_hoi_s0/take6/start_v1.sh take6_v1 10000
