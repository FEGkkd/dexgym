# see road.py
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; S=scripts/bimanual_hoi_s0/cube1_wristobs; D=$S/deploy; P=/DATA/dexgym/venv/bin/python; A=artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt; B=artifacts/cube_new1/deploy/${BUNDLE:-new1_s_39000_low}.npz
C=$(env LITTLE=0.06,15 $P ../tmp/road.py "$B")
exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; while pgrep -f "check_si[m]" >/dev/null; do sleep 2; done
rm -f ../logs/road1.done; PART=stick CARD=1 bash $S/sim2sim/run.sh ../deploy/check_sim.py $A $B artifacts/cube_new1/sim2sim/road1 8 "$C" > ../logs/road1.log 2>&1; echo done > ../logs/road1.done
