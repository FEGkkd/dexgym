# new1_m: new1_l from 24000 on, with a world model that is told finger strength, finger friction and joint friction (the policy is not).
# Test before: 250 updates from new1_l 23000, finger prediction error 0.28 told, 0.47 not told (logs/smoke_ctx1.log, smoke_ctx0.log).
# 500 iterations for the world model first; same settings otherwise; to 41000 (chris 2026-12-24 01:06).
cd /DATA/dexgym/wristobs; C=code/artifacts/cube_new1/runs/new1_l/checkpoint_24000.pt
while [ ! -s $C ] || [ ! -s ${C%.pt}.actor.pt ]; do sleep 5; done; sleep 25
[ ! -e code/artifacts/cube_new1/runs/new1_m ] || { echo "new1_m exists"; exit 3; }
/DATA/dexgym/venv/bin/python -c "import torch,sys; print('checkpoint reads,', torch.load(sys.argv[1],map_location='cpu',weights_only=True,mmap=True)['engine']['iteration'])" $C || exit 4
P=$(pgrep -f "runs/new1_[l] --iterations"); echo "stopping new1_l: $P"; kill $P; for i in $(seq 30); do kill -0 $P 2>/dev/null || break; sleep 2; done; sleep 5
HAND_CONTEXT=1 NAME=new1_m WARM=/DATA/dexgym/wristobs/$C WMO=24500 GAP_RAMP=0,1 END=41000 exec bash start_gap.sh > logs/new1_m.log 2>&1
