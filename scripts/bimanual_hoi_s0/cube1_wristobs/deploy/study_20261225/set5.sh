# [TAG=s7b SEED=50000] set5.sh NAME...: the fixed exam set (set5.py) for policies whose robot package exists
cd /DATA/dexgym/wristobs/tmp; echo 1000 > /proc/self/oom_score_adj; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1 TAG=${TAG:-s7} SEED=${SEED:-0}; S=scripts/bimanual_hoi_s0/cube1_wristobs
for N in "$@"; do /DATA/dexgym/venv/bin/python -W ignore m2/set5.py make $N > /dev/null || exit 1
( cd ../code; exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; J=$(awk '/MemAvailable/{j=int(($2/1024-3500)/250); if(j>11)j=11; print (j<2?2:j)}' /proc/meminfo)
  PART=stick CARD=1 nice -n 5 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/sink/check_sim_hold.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt artifacts/cube_new1/deploy/new1_v_42000_low.npz artifacts/cube_new1/sim2sim/${TAG}_$N $J ../tmp/why/${TAG}_$N.json > ../logs/${TAG}_$N.log 2>&1 )
echo "$(date +%H:%M) $(cd m2; nice -n 5 /DATA/dexgym/venv/bin/python -W ignore set5.py sum $N | tail -1)"; done
