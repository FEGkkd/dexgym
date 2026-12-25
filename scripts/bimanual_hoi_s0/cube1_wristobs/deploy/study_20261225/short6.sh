cd /DATA/dexgym/wristobs/tmp; echo 1000 > /proc/self/oom_score_adj; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; S=scripts/bimanual_hoi_s0/cube1_wristobs; T=short6
/DATA/dexgym/venv/bin/python -W ignore m2/short6.py make
( cd /DATA/dexgym/wristobs/code; exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; J=$(awk '/MemAvailable/{j=int(($2/1024-3500)/250); if(j>11)j=11; print (j<2?2:j)}' /proc/meminfo); date +%T
  PART=stick CARD=1 nice -n 5 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/sink/check_sim_hold.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt artifacts/cube_new1/deploy/new1_v_42000_low.npz artifacts/cube_new1/sim2sim/$T $J ../tmp/why/$T.json > ../logs/$T.log 2>&1 ); date +%T
/DATA/dexgym/venv/bin/python -W ignore m2/short6.py sum; echo done > ../logs/short6.done
