# run.sh RUN ITER GRIP SEEDS NAME...: one batch per NAME through the lock
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; S=scripts/bimanual_hoi_s0/cube1_wristobs; P=/DATA/dexgym/venv/bin/python
R=$1 I=$2 G=$3 Z=$4; shift 4
for n in "$@"; do T=dr_${R}_${I}_x${G}_${Z//,/-}_$n; [ -e ../logs/$T.done ] && continue
 $P ../tmp/dr/cases.py ../tmp/dr/$T.json $R $I $G $Z $n > /dev/null || { echo "bad $n"; continue; }
 ( exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; while pgrep -f "check_si[m]" >/dev/null; do sleep 1; done
 J=$(awk '/MemAvailable/{j=int(($2/1024-2900)/250); if(j>16)j=16; print (j<2?2:j)}' /proc/meminfo); t=$(date +%s)
 PART=stick CARD=1 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/dr/check_sim_dr.py artifacts/cube_new1/runs/$R/checkpoint_$I.actor.pt artifacts/cube_new1/deploy/${R}_${I}_low.npz artifacts/cube_new1/sim2sim/$T $J ../tmp/dr/$T.json > ../logs/$T.log 2>&1
 echo done > ../logs/$T.done; echo "$(date +%T) $T $(( $(date +%s)-t )) s $J workers $(tail -1 ../logs/$T.log | cut -c1-80)" >> ../tmp/dr/progress.txt )
done
