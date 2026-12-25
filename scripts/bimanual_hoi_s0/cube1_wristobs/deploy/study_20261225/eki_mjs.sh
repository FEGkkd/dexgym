# eki_mj.sh NAME ROUNDS: fit the two-arm simulation to the robot runs, from NAME0; on the processor only
cd /DATA/dexgym/wristobs/tmp/ruler; echo 1000 > /proc/self/oom_score_adj; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; T=$1; P="nice -n 5 /DATA/dexgym/venv/bin/python -W ignore"; S=scripts/bimanual_hoi_s0/cube1_wristobs
for i in $(seq 0 $2); do n=$T$i; C=/DATA/dexgym/wristobs/tmp/why/$n.json; $P eki_mjs.py cases $n $C || exit 1; O=/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/fitmj_$n
 ( cd /DATA/dexgym/wristobs/code; exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; J=$(awk '/MemAvailable/{j=int(($2/1024-3500)/250); if(j>11)j=11; print (j<2?2:j)}' /proc/meminfo)
   PART=stick CARD=1 nice -n 5 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/sink/check_sim_hold.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt artifacts/cube_new1/deploy/new1_v_42000_low.npz artifacts/cube_new1/sim2sim/fitmj_$n $J $C > ../logs/fitmj_$n.log 2>&1 )
 echo "round $i $(date +%H:%M)"; $P eki_mjs.py feats $n fitmj_$n && rm -rf "$O"   # my own recordings of this round, 700 MB; the features are saved
 if [ $i = $2 ]; then $P eki_mjs.py step $n - $2; else $P eki_mjs.py step $n $T$((i+1)) $2; fi; done; echo "fit done"
