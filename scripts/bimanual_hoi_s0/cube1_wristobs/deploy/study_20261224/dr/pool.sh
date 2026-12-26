# pool.sh: takes the next 48 runs from pool.txt (lines RUN ITER GRIP SEED NAME = 32 runs each) per turn at the lock; append lines while it runs; stop with pool.stop
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; S=scripts/bimanual_hoi_s0/cube1_wristobs; P=/DATA/dexgym/venv/bin/python; D=/DATA/dexgym/wristobs/tmp/dr; b=0
while [ ! -e $D/pool.stop ]; do b=$(ls $D/batch_*.json 2>/dev/null | wc -l); T=dr_batch_$(printf %03d $b); J0=$D/batch_$(printf %03d $b).json
 W=$($P $D/take.py $J0) || { sleep 3; continue; }   # "RUN ITER"
 set -- $W
 ( exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; while pgrep -f "check_si[m]" >/dev/null; do sleep 1; done
 J=$(awk '/MemAvailable/{j=int(($2/1024-2900)/250); if(j>10)j=10; print (j<2?2:j)}' /proc/meminfo); t=$(date +%s)
 echo $((t+88)) > $D/go; PART=stick CARD=1 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/dr/check_sim_dr.py artifacts/cube_new1/runs/$1/checkpoint_$2.actor.pt artifacts/cube_new1/deploy/$1_$2_low.npz artifacts/cube_new1/sim2sim/$T $J $J0 > ../logs/$T.log 2>&1
 while [ $(date +%s) -lt $((t+88)) ] && pgrep -f "tmp/dr/rol[l].py" > /dev/null; do sleep .5; done; rm -f $D/go; for i in $(seq 60); do ls $D/busy_* > /dev/null 2>&1 || break; sleep .5; done; echo done > ../logs/$T.done; echo "$(date +%T) $T $(( $(date +%s)-t )) s $J workers $(tail -1 ../logs/$T.log | cut -c1-60)" >> $D/progress.txt )
done
