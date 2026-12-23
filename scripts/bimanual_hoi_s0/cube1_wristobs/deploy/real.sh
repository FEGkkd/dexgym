# real.sh RUN ITER...: friction .5 (chris), start poses of the three robot runs, block 49.95 x 49.95 x 99.87 (chris, tool error corrected) and 3 cases with a block 1.6 mm smaller;
# real = with the robot's finger errors and picture errors, plain = without
echo 1000 > /proc/self/oom_score_adj
cd /DATA/dexgym/wristobs/code; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; D=scripts/bimanual_hoi_s0/cube1_wristobs; run=$1; shift
for it in "$@"; do A=artifacts/cube_new1/runs/$run/checkpoint_$it.actor.pt; B=artifacts/cube_new1/deploy/${run}_${it}_low.npz; O=artifacts/cube_new1/sim2sim/real_${run}_$it
  while [ ! -s $A ]; do sleep 15; done; sleep 8
  [ -s $B ] || CARD=1 bash $D/sim2sim/run.sh ../deploy/swap_net.py artifacts/cube_new1/deploy/n15_s3_a.npz $A $B
  C=$(python3 $D/deploy/real_cases.py $B)
  for i in $(seq 100); do [ $(free -m | awk 'NR==2{print $7}') -gt 11000 ] && break; sleep 5; done
  PART=stick CARD=1 bash $D/sim2sim/run.sh ../deploy/check_sim.py $A $B $O ${W:-4} "$C" > /DATA/dexgym/wristobs/logs/real_${run}_$it.log 2>&1
  /DATA/dexgym/venv/bin/python $D/deploy/real_sum.py $O $run $it
done
