# one MuJoCo batch with everything written into tmp/m2/c: the joined candidates on the same exam robots
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; O=../tmp/m2/c; P=/DATA/dexgym/venv/bin/python; T=$1; G=$2; Z=$3; N=$4; D=artifacts/cube_new1/deploy
$P ../tmp/sink/cases.py $O/$T.json 0 $G $Z $N "h1={\"bundle\":\"$D/new1_h1_41000_low.npz\"}" "h2={\"bundle\":\"$O/new1_h2_42000_low.npz\"}" "h3={\"bundle\":\"$O/new1_h3_42000_low.npz\"}" "s39={\"bundle\":\"$D/new1_s_39000_low.npz\"}" || exit 1
exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; while pgrep -f "check_si[m]" >/dev/null; do sleep 1; done
J=$(awk "/MemAvailable/{j=int((\$2/1024-2900)/250); if(j>13)j=13; print (j<2?2:j)}" /proc/meminfo); t=$(date +%s)
PART=stick CARD=1 bash scripts/bimanual_hoi_s0/cube1_wristobs/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/why/check_sim_why.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt $D/new1_s_39000_low.npz $O/$T.out $J $O/$T.json > $O/$T.log 2>&1; echo "$T $(( $(date +%s)-t )) s $J workers" >> $O/$T.log; echo done > $O/$T.done
